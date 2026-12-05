"""Hard risk guardrails, kill switches, and quote invariant enforcement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal


@dataclass(slots=True)
class RiskConfig:
    """Configuration for hard risk limits and kill switches."""

    max_inv: int = 50
    min_size: int = 1
    tick_size: float = 0.01
    max_drawdown: float = 500.0
    max_stale_ticks: int = 5
    max_feed_lag: float = 2.0


class RiskManager:
    """Enforces hard invariants that override all alpha/quoting outputs."""

    def __init__(self, cfg: RiskConfig | None = None) -> None:
        self.cfg = cfg or RiskConfig()
        exp = Decimal(str(self.cfg.tick_size)).as_tuple().exponent
        self._tick_decimals = max(0, -int(exp)) if isinstance(exp, int) else 4
        self.reset()

    def reset(self) -> None:
        """Reset stateful drawdown and staleness trackers."""
        self.peak_pnl: float = 0.0
        self.drawdown: float = 0.0
        self.drawdown_tripped: bool = False
        self.stale_tripped: bool = False
        self._last_feed_time: float | None = None
        self._stale_count: int = 0
        self.last_valid_fair: float | None = None

    def _floor_tick(self, price: float) -> float:
        t = self.cfg.tick_size
        ticks = max(1, math.floor((price + 1e-12) / t))
        return round(ticks * t, self._tick_decimals)

    def _ceil_tick(self, price: float) -> float:
        t = self.cfg.tick_size
        ticks = max(1, math.ceil((price - 1e-12) / t))
        return round(ticks * t, self._tick_decimals)

    def apply(
        self,
        timestamp: int,
        feed_time: float,
        fair: float,
        inventory: int,
        pnl: float,
        raw_bid_px: float | None,
        raw_bid_sz: int,
        raw_ask_px: float | None,
        raw_ask_sz: int,
        reason: str = "OK",
    ) -> tuple[float | None, int, float | None, int, str]:
        """Sanitize and clamp candidate quotes to satisfy all hard risk invariants."""
        # Track last valid fair for safe NaN fallback.
        if math.isfinite(fair) and fair > 0:
            self.last_valid_fair = fair

        # 1. Update drawdown & check drawdown kill switch.
        if math.isfinite(pnl):
            self.peak_pnl = max(self.peak_pnl, pnl)
            self.drawdown = pnl - self.peak_pnl
            if self.drawdown <= -abs(self.cfg.max_drawdown):
                self.drawdown_tripped = True

        if self.drawdown_tripped:
            return None, 0, None, 0, "KILL_MAX_DRAWDOWN"

        # 2. Check stale data feed kill switch.
        if not math.isfinite(feed_time):
            self.stale_tripped = True
            return None, 0, None, 0, "KILL_STALE_FEED"

        lag = float(timestamp) - feed_time
        if lag > self.cfg.max_feed_lag:
            self.stale_tripped = True
            return None, 0, None, 0, "KILL_STALE_FEED"

        if self._last_feed_time is not None and feed_time <= self._last_feed_time:
            self._stale_count += 1
        else:
            self._stale_count = 0
        self._last_feed_time = feed_time

        if self._stale_count >= self.cfg.max_stale_ticks:
            self.stale_tripped = True
            return None, 0, None, 0, "KILL_STALE_FEED"
        self.stale_tripped = False

        # 3. NaN / Inf fallback to widened quotes around last valid fair.
        bid_invalid = raw_bid_px is not None and (not math.isfinite(raw_bid_px) or raw_bid_px <= 0)
        ask_invalid = raw_ask_px is not None and (not math.isfinite(raw_ask_px) or raw_ask_px <= 0)
        if bid_invalid or ask_invalid or not math.isfinite(fair) or fair <= 0:
            if self.last_valid_fair is None or not math.isfinite(self.last_valid_fair):
                return None, 0, None, 0, "NAN_FALLBACK_PULLED"
            wide_half = max(5.0 * self.cfg.tick_size, 0.01 * self.last_valid_fair)
            raw_bid_px = self.last_valid_fair - wide_half
            raw_ask_px = self.last_valid_fair + wide_half
            raw_bid_sz = self.cfg.min_size
            raw_ask_sz = self.cfg.min_size
            reason = "NAN_FALLBACK_WIDENED"

        # 4. Enforce hard inventory limits: |inventory| <= max_inv.
        max_inv = self.cfg.max_inv
        bid_headroom = max_inv - inventory
        ask_headroom = max_inv + inventory

        bid_px = raw_bid_px
        ask_px = raw_ask_px
        bid_sz = max(0, int(raw_bid_sz)) if bid_px is not None else 0
        ask_sz = max(0, int(raw_ask_sz)) if ask_px is not None else 0

        if bid_headroom <= 0:
            bid_px = None
            bid_sz = 0
            if reason == "OK":
                reason = "INV_CAP_MAX_LONG"
        elif bid_px is not None and bid_sz > 0:
            bid_sz = min(bid_sz, bid_headroom)
            if bid_sz < self.cfg.min_size:
                bid_sz = min(self.cfg.min_size, bid_headroom)

        if ask_headroom <= 0:
            ask_px = None
            ask_sz = 0
            if reason == "OK":
                reason = "INV_CAP_MAX_SHORT"
        elif ask_px is not None and ask_sz > 0:
            ask_sz = min(ask_sz, ask_headroom)
            if ask_sz < self.cfg.min_size:
                ask_sz = min(self.cfg.min_size, ask_headroom)

        # 5. Snap to tick grid.
        if bid_px is not None and bid_sz > 0:
            bid_px = self._floor_tick(bid_px)
        else:
            bid_px = None
            bid_sz = 0

        if ask_px is not None and ask_sz > 0:
            ask_px = self._ceil_tick(ask_px)
        else:
            ask_px = None
            ask_sz = 0

        # 6. Guarantee strictly non-crossed quotes: bid < ask always.
        if bid_px is not None and ask_px is not None:
            if bid_px >= ask_px:
                t = self.cfg.tick_size
                mid_tick = self._floor_tick(0.5 * (bid_px + ask_px))
                bid_px = self._floor_tick(max(t, mid_tick - t))
                ask_px = self._ceil_tick(bid_px + t)
                if bid_px >= ask_px:
                    ask_px = round(bid_px + t, self._tick_decimals)

        return bid_px, bid_sz, ask_px, ask_sz, reason
