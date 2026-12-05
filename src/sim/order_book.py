"""Price-time priority limit order book matching engine."""

from __future__ import annotations

import bisect
import math
from collections import deque
from decimal import Decimal

from src.types import Fill, Order, Side


class OrderBook:
    """In-memory L2/L3 limit order book with price-time priority and STP."""

    def __init__(self, tick_size: float = 0.01) -> None:
        if tick_size <= 0 or not math.isfinite(tick_size):
            raise ValueError(f"tick_size must be positive finite, got {tick_size}")
        self.tick_size = float(tick_size)
        exp = Decimal(str(tick_size)).as_tuple().exponent
        self.tick_decimals = max(0, -int(exp)) if isinstance(exp, int) else 4

        # _bid_ticks kept ascending (best bid is [-1])
        # _ask_ticks kept descending (best ask is [-1])
        self._bids: dict[int, deque[Order]] = {}
        self._bid_ticks: list[int] = []
        self._asks: dict[int, deque[Order]] = {}
        self._ask_ticks: list[int] = []

        self._orders: dict[int, tuple[Side, int, Order]] = {}
        self._agent_orders: dict[str, set[int]] = {}
        self._next_order_id = 1
        self._next_trade_id = 1
        self.last_price: float = 0.0

    def to_tick(self, price: float) -> int:
        """Convert float price to integer tick index."""
        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid price for tick conversion: {price}")
        return max(1, int(round(price / self.tick_size)))

    def from_tick(self, tick: int) -> float:
        """Convert integer tick index back to quantized float price."""
        return round(tick * self.tick_size, self.tick_decimals)

    def quantize(self, price: float) -> float:
        """Snap price to the nearest valid positive tick on the grid."""
        return self.from_tick(self.to_tick(price))

    def best_bid(self) -> tuple[float, int] | None:
        """Return (price, total_size) at the best bid, or None if empty."""
        while self._bid_ticks:
            tick = self._bid_ticks[-1]
            q = self._bids.get(tick)
            if q:
                return self.from_tick(tick), sum(o.remaining for o in q)
            self._bid_ticks.pop()
            self._bids.pop(tick, None)
        return None

    def best_ask(self) -> tuple[float, int] | None:
        """Return (price, total_size) at the best ask, or None if empty."""
        while self._ask_ticks:
            tick = self._ask_ticks[-1]
            q = self._asks.get(tick)
            if q:
                return self.from_tick(tick), sum(o.remaining for o in q)
            self._ask_ticks.pop()
            self._asks.pop(tick, None)
        return None

    def mid_price(self) -> float | None:
        """Return mid-price if both sides are present, else None."""
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is None or ba is None:
            return None
        return 0.5 * (bb[0] + ba[0])

    def spread(self) -> float | None:
        """Return top-of-book spread if both sides are present, else None."""
        bb = self.best_bid()
        ba = self.best_ask()
        if bb is None or ba is None:
            return None
        return ba[0] - bb[0]

    def get_l2_snapshot(self, depth: int = 10) -> tuple[list[tuple[float, int]], list[tuple[float, int]]]:
        """Return (bids_desc, asks_asc) up to `depth` price levels."""
        bids: list[tuple[float, int]] = []
        for tick in reversed(self._bid_ticks):
            q = self._bids.get(tick)
            if q:
                sz = sum(o.remaining for o in q)
                if sz > 0:
                    bids.append((self.from_tick(tick), sz))
                    if len(bids) >= depth:
                        break

        asks: list[tuple[float, int]] = []
        for tick in reversed(self._ask_ticks):
            q = self._asks.get(tick)
            if q:
                sz = sum(o.remaining for o in q)
                if sz > 0:
                    asks.append((self.from_tick(tick), sz))
                    if len(asks) >= depth:
                        break
        return bids, asks

    def get_agent_order_prices(self, agent_id: str) -> dict[Side, set[float]]:
        """Return resting order prices grouped by side for a given agent."""
        out: dict[Side, set[float]] = {"BUY": set(), "SELL": set()}
        for oid in self._agent_orders.get(agent_id, ()):
            info = self._orders.get(oid)
            if info is not None:
                side, _, order = info
                out[side].add(order.price)
        return out

    def submit_limit_order(
        self,
        agent_id: str,
        side: Side,
        price: float,
        size: int,
        timestamp: int,
    ) -> tuple[int, list[Fill]]:
        """Submit a limit order; matches crossing liquidity first, then rests remainder."""
        if size <= 0:
            raise ValueError(f"Order size must be positive, got {size}")
        tick = self.to_tick(price)
        q_price = self.from_tick(tick)
        oid = self._next_order_id
        self._next_order_id += 1
        order = Order(
            order_id=oid,
            agent_id=agent_id,
            side=side,
            price=q_price,
            size=int(size),
            remaining=int(size),
            timestamp=timestamp,
            order_type="LIMIT",
        )
        fills = self._match_incoming(order, limit_tick=tick)
        if order.remaining > 0:
            self._rest_order(order, tick)
        return oid, fills

    def submit_market_order(
        self,
        agent_id: str,
        side: Side,
        size: int,
        timestamp: int,
    ) -> list[Fill]:
        """Submit an aggressive market order; unfilled remainder is cancelled (IOC)."""
        if size <= 0:
            raise ValueError(f"Order size must be positive, got {size}")
        oid = self._next_order_id
        self._next_order_id += 1
        order = Order(
            order_id=oid,
            agent_id=agent_id,
            side=side,
            price=0.0,
            size=int(size),
            remaining=int(size),
            timestamp=timestamp,
            order_type="MARKET",
        )
        return self._match_incoming(order, limit_tick=None)

    def cancel_order(self, order_id: int) -> bool:
        """Cancel a resting order by ID. Returns True if found and removed."""
        info = self._orders.pop(order_id, None)
        if info is None:
            return False
        side, tick, order = info
        agent_set = self._agent_orders.get(order.agent_id)
        if agent_set is not None:
            agent_set.discard(order_id)

        book = self._bids if side == "BUY" else self._asks
        ticks = self._bid_ticks if side == "BUY" else self._ask_ticks
        q = book.get(tick)
        if q is not None:
            try:
                q.remove(order)
            except ValueError:
                pass
            if not q:
                book.pop(tick, None)
                self._remove_tick(ticks, tick, ascending=(side == "BUY"))
        return True

    def cancel_agent_orders(self, agent_id: str) -> int:
        """Cancel all resting orders belonging to `agent_id`."""
        oids = list(self._agent_orders.get(agent_id, ()))
        count = 0
        for oid in oids:
            if self.cancel_order(oid):
                count += 1
        return count

    def replace_agent_quotes(
        self,
        agent_id: str,
        bid_price: float | None,
        bid_size: int,
        ask_price: float | None,
        ask_size: int,
        timestamp: int,
    ) -> list[Fill]:
        """Atomically cancel existing quotes for `agent_id` and post new quotes."""
        self.cancel_agent_orders(agent_id)
        fills: list[Fill] = []
        if bid_price is not None and bid_size > 0 and ask_price is not None and ask_size > 0:
            if bid_price >= ask_price:
                raise ValueError(f"Crossed quote rejected: bid={bid_price} >= ask={ask_price}")
        if bid_price is not None and bid_size > 0:
            _, b_fills = self.submit_limit_order(agent_id, "BUY", bid_price, bid_size, timestamp)
            fills.extend(b_fills)
        if ask_price is not None and ask_size > 0:
            _, a_fills = self.submit_limit_order(agent_id, "SELL", ask_price, ask_size, timestamp)
            fills.extend(a_fills)
        return fills

    def _match_incoming(self, order: Order, limit_tick: int | None) -> list[Fill]:
        fills: list[Fill] = []
        is_buy = order.side == "BUY"
        opp_book = self._asks if is_buy else self._bids
        opp_ticks = self._ask_ticks if is_buy else self._bid_ticks

        while order.remaining > 0 and opp_ticks:
            best_tick = opp_ticks[-1]
            if limit_tick is not None:
                if is_buy and best_tick > limit_tick:
                    break
                if not is_buy and best_tick < limit_tick:
                    break

            q = opp_book.get(best_tick)
            if not q:
                opp_ticks.pop()
                opp_book.pop(best_tick, None)
                continue

            while order.remaining > 0 and q:
                resting = q[0]
                # Self-trade prevention: cancel resting self order instead of matching.
                if resting.agent_id == order.agent_id:
                    q.popleft()
                    self._orders.pop(resting.order_id, None)
                    aset = self._agent_orders.get(resting.agent_id)
                    if aset is not None:
                        aset.discard(resting.order_id)
                    continue

                qty = min(order.remaining, resting.remaining)
                trade_px = resting.price
                order.remaining -= qty
                resting.remaining -= qty
                self.last_price = trade_px

                tid = self._next_trade_id
                self._next_trade_id += 1
                fills.append(
                    Fill(
                        trade_id=tid,
                        price=trade_px,
                        size=qty,
                        aggressor_side=order.side,
                        maker_order_id=resting.order_id,
                        taker_order_id=order.order_id,
                        maker_id=resting.agent_id,
                        taker_id=order.agent_id,
                        timestamp=order.timestamp,
                    )
                )

                if resting.remaining == 0:
                    q.popleft()
                    self._orders.pop(resting.order_id, None)
                    aset = self._agent_orders.get(resting.agent_id)
                    if aset is not None:
                        aset.discard(resting.order_id)

            if not q:
                opp_ticks.pop()
                opp_book.pop(best_tick, None)

        return fills

    def _rest_order(self, order: Order, tick: int) -> None:
        is_buy = order.side == "BUY"
        book = self._bids if is_buy else self._asks
        ticks = self._bid_ticks if is_buy else self._ask_ticks
        if tick not in book:
            book[tick] = deque()
            self._insert_tick(ticks, tick, ascending=is_buy)
        book[tick].append(order)
        self._orders[order.order_id] = (order.side, tick, order)
        self._agent_orders.setdefault(order.agent_id, set()).add(order.order_id)

    @staticmethod
    def _insert_tick(ticks: list[int], tick: int, ascending: bool) -> None:
        if ascending:
            bisect.insort(ticks, tick)
        else:
            # Keep descending: insert at position where -ticks is ascending.
            lo, hi = 0, len(ticks)
            while lo < hi:
                mid = (lo + hi) // 2
                if ticks[mid] > tick:
                    lo = mid + 1
                else:
                    hi = mid
            ticks.insert(lo, tick)

    @staticmethod
    def _remove_tick(ticks: list[int], tick: int, ascending: bool) -> None:
        if ascending:
            idx = bisect.bisect_left(ticks, tick)
            if idx < len(ticks) and ticks[idx] == tick:
                ticks.pop(idx)
        else:
            lo, hi = 0, len(ticks)
            while lo < hi:
                mid = (lo + hi) // 2
                if ticks[mid] > tick:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < len(ticks) and ticks[lo] == tick:
                ticks.pop(lo)
