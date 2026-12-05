"""Simulated market participants: noise, informed, sniper, spoofer, competing MM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.sim.order_book import OrderBook
from src.types import Fill, MarketSnapshot, QuoteAction, Side


class QuotingAgent(Protocol):
    """Protocol implemented by market-making agents evaluated in the simulator."""

    agent_id: str

    def on_tick(
        self,
        snapshot: MarketSnapshot,
        inventory: int,
        cash: float,
        own_fills: list[Fill],
    ) -> QuoteAction:
        ...

    def reset(self) -> None:
        ...


@dataclass(slots=True)
class ParticipantConfig:
    """Arrival and aggressiveness configuration for background/adversarial flow."""

    noise_arrival_rate: float = 2.4
    noise_passive_levels: int = 3
    noise_passive_size: int = 12
    noise_market_size_min: int = 1
    noise_market_size_max: int = 5
    informed_prob: float = 0.35
    informed_size: int = 8
    sniper_prob: float = 0.45
    sniper_size: int = 6
    spoofer_prob: float = 0.15
    spoofer_size: int = 120


class NoiseTrader:
    """Poisson arrivals with random sides plus background book depth maintenance."""

    def __init__(self, agent_id: str = "noise", cfg: ParticipantConfig | None = None) -> None:
        self.agent_id = agent_id
        self.cfg = cfg or ParticipantConfig()

    def replenish_book(
        self,
        book: OrderBook,
        fundamental: float,
        half_spread_ticks: int,
        rng: np.random.Generator,
        timestamp: int,
    ) -> list[Fill]:
        """Refresh background passive depth around fundamental price."""
        book.cancel_agent_orders(self.agent_id)
        fills: list[Fill] = []
        tick = book.tick_size
        base_half = max(1, half_spread_ticks) * tick
        for lvl in range(self.cfg.noise_passive_levels):
            offset = base_half + lvl * tick * 2
            bid_px = book.quantize(max(tick, fundamental - offset))
            ask_px = book.quantize(max(bid_px + tick, fundamental + offset))
            sz_b = max(1, int(rng.integers(max(2, self.cfg.noise_passive_size // 2), self.cfg.noise_passive_size + 5)))
            sz_a = max(1, int(rng.integers(max(2, self.cfg.noise_passive_size // 2), self.cfg.noise_passive_size + 5)))
            _, fb = book.submit_limit_order(self.agent_id, "BUY", bid_px, sz_b, timestamp)
            _, fa = book.submit_limit_order(self.agent_id, "SELL", ask_px, sz_a, timestamp)
            fills.extend(fb)
            fills.extend(fa)
        return fills

    def step(
        self,
        book: OrderBook,
        fundamental: float,
        rng: np.random.Generator,
        timestamp: int,
    ) -> list[Fill]:
        """Submit Poisson-distributed market orders with slight fundamental anchor."""
        fills: list[Fill] = []
        n_arrivals = int(rng.poisson(self.cfg.noise_arrival_rate))
        mid = book.mid_price()
        # Slight mean-reverting tilt if book mid drifts far from fundamental.
        buy_prob = 0.5
        if mid is not None and fundamental > 0:
            diff = (fundamental - mid) / fundamental
            buy_prob = float(np.clip(0.5 + 8.0 * diff, 0.35, 0.65))

        for _ in range(n_arrivals):
            side: Side = "BUY" if rng.random() < buy_prob else "SELL"
            size = int(rng.integers(self.cfg.noise_market_size_min, self.cfg.noise_market_size_max + 1))
            # Use distinct taker ID so STP does not cancel resting background noise depth.
            fills.extend(book.submit_market_order(f"{self.agent_id}_taker", side, size, timestamp))
        return fills


class InformedTrader:
    """Knows upcoming fundamental price move and trades aggressively just before it."""

    def __init__(self, agent_id: str = "informed", cfg: ParticipantConfig | None = None) -> None:
        self.agent_id = agent_id
        self.cfg = cfg or ParticipantConfig()

    def step(
        self,
        book: OrderBook,
        current_fundamental: float,
        future_fundamental: float,
        trigger_rel: float,
        rng: np.random.Generator,
        timestamp: int,
        forced_side: Side | None = None,
    ) -> list[Fill]:
        """Trade aggressively when upcoming fundamental move exceeds `trigger_rel`."""
        fills: list[Fill] = []
        side: Side | None = forced_side
        if side is None and current_fundamental > 0:
            rel_move = (future_fundamental - current_fundamental) / current_fundamental
            if rel_move >= trigger_rel:
                side = "BUY"
            elif rel_move <= -trigger_rel:
                side = "SELL"

        if side is None:
            return fills

        if forced_side is not None or rng.random() < self.cfg.informed_prob:
            # Hit resting liquidity up to future fundamental value.
            limit_px = book.quantize(max(book.tick_size, future_fundamental))
            sz = max(1, int(self.cfg.informed_size + rng.integers(0, 5)))
            _, f = book.submit_limit_order(self.agent_id, side, limit_px, sz, timestamp)
            fills.extend(f)
            # Cancel unfilled remainder so informed trader acts like IOC/aggressive taker.
            book.cancel_agent_orders(self.agent_id)
        return fills


class MomentumSniper:
    """Detects stale quotes after a price move and snipes mispriced resting orders."""

    def __init__(self, agent_id: str = "sniper", cfg: ParticipantConfig | None = None) -> None:
        self.agent_id = agent_id
        self.cfg = cfg or ParticipantConfig()

    def step(
        self,
        book: OrderBook,
        fundamental: float,
        prev_fundamental: float,
        rng: np.random.Generator,
        timestamp: int,
    ) -> list[Fill]:
        """Snipe resting bids above fundamental or asks below fundamental."""
        fills: list[Fill] = []
        if rng.random() > self.cfg.sniper_prob:
            return fills

        move = fundamental - prev_fundamental
        bb = book.best_bid()
        ba = book.best_ask()
        # Snipe stale bid when price dropped below best bid.
        if bb is not None and bb[0] > fundamental + book.tick_size:
            sz = min(bb[1], self.cfg.sniper_size)
            if sz > 0:
                fills.extend(book.submit_market_order(self.agent_id, "SELL", sz, timestamp))
        # Snipe stale ask when price jumped above best ask.
        if ba is not None and ba[0] < fundamental - book.tick_size:
            sz = min(ba[1], self.cfg.sniper_size)
            if sz > 0:
                fills.extend(book.submit_market_order(self.agent_id, "BUY", sz, timestamp))
        # Also follow strong momentum bursts.
        if abs(move) > 2.5 * book.tick_size and rng.random() < 0.5:
            side: Side = "BUY" if move > 0 else "SELL"
            fills.extend(book.submit_market_order(self.agent_id, side, max(1, self.cfg.sniper_size // 2), timestamp))
        return fills


class Spoofer:
    """Posts large deceptive limit orders to distort naive fair value, then cancels."""

    def __init__(self, agent_id: str = "spoofer", cfg: ParticipantConfig | None = None) -> None:
        self.agent_id = agent_id
        self.cfg = cfg or ParticipantConfig()
        self._active_side: Side | None = None

    def clear(self, book: OrderBook) -> None:
        """Cancel all prior spoof orders before matching or at tick start."""
        book.cancel_agent_orders(self.agent_id)

    def post_spoof(
        self,
        book: OrderBook,
        fundamental: float,
        rng: np.random.Generator,
        timestamp: int,
    ) -> list[Fill]:
        """Place large non-marketable fake depth 1-2 ticks behind BBO."""
        self.clear(book)
        if rng.random() > self.cfg.spoofer_prob:
            return []

        side: Side = "BUY" if rng.random() < 0.5 else "SELL"
        self._active_side = side
        bb = book.best_bid()
        ba = book.best_ask()
        tick = book.tick_size
        if side == "BUY":
            ref = bb[0] if bb is not None else fundamental - 2 * tick
            px = book.quantize(max(tick, ref - tick))
        else:
            ref = ba[0] if ba is not None else fundamental + 2 * tick
            px = book.quantize(max(tick, ref + tick))

        _, fills = book.submit_limit_order(self.agent_id, side, px, self.cfg.spoofer_size, timestamp)
        return fills
