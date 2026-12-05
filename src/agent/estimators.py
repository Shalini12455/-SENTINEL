"""Online estimators for microprice fair value, EWMA volatility, and arrival decay k."""

from __future__ import annotations

import math

from src.types import Fill, MarketSnapshot


class OnlineEstimators:
    """Adaptive online estimators with zero look-ahead and NaN/edge-case safety."""

    def __init__(
        self,
        tick_size: float = 0.01,
        vol_lambda: float = 0.94,
        k_alpha: float = 0.08,
        initial_sigma_rel: float = 0.001,
        initial_k: float = 6000.0,
        k_min: float = 500.0,
        k_max: float = 25000.0,
    ) -> None:
        self.tick_size = tick_size
        self.vol_lambda = vol_lambda
        self.k_alpha = k_alpha
        self.initial_sigma_rel = initial_sigma_rel
        self.initial_k = initial_k
        self.k_min = k_min
        self.k_max = k_max
        self.reset()

    def reset(self) -> None:
        """Reset all online state between episodes."""
        self.last_fair: float | None = None
        self.last_mid: float | None = None
        self.last_spread: float = max(2.0 * self.tick_size, 0.02)
        self.var_rel: float = self.initial_sigma_rel ** 2
        self.sigma_rel: float = self.initial_sigma_rel
        self.sigma_px: float = 0.1
        self.k: float = self.initial_k
        self.ewma_fill_rate: float = 0.15
        self.ewma_half_spread_rel: float = 0.0003
        self._initialized_vol = False

    @staticmethod
    def _best_valid_level(levels: list[tuple[float, int]]) -> tuple[float, int] | None:
        for px, sz in levels:
            if math.isfinite(px) and px > 0 and math.isfinite(sz) and sz > 0:
                return float(px), int(sz)
        return None

    def update(
        self,
        snapshot: MarketSnapshot,
        own_fills: list[Fill],
        quoted_sides: int,
        last_half_spread: float | None,
    ) -> tuple[float, float, float, float]:
        """Update fair value, volatility, and arrival decay k from current snapshot.

        Returns:
            (fair, mid_ref, sigma_px, k)
        """
        bb = self._best_valid_level(snapshot.bids)
        ba = self._best_valid_level(snapshot.asks)

        # 1. Fair value via microprice with one-sided / empty / crossed fallbacks.
        if bb is not None and ba is not None:
            bid_px, bid_sz = bb
            ask_px, ask_sz = ba
            if bid_px < ask_px:
                fair = (bid_px * ask_sz + ask_px * bid_sz) / (bid_sz + ask_sz)
                mid_ref = 0.5 * (bid_px + ask_px)
                self.last_spread = ask_px - bid_px
            else:
                # Crossed or locked incoming market: use midpoint safely.
                mid_ref = 0.5 * (bid_px + ask_px)
                fair = mid_ref
        elif bb is not None:
            bid_px, _ = bb
            mid_ref = bid_px + 0.5 * self.last_spread
            fair = mid_ref
        elif ba is not None:
            ask_px, _ = ba
            mid_ref = max(self.tick_size, ask_px - 0.5 * self.last_spread)
            fair = mid_ref
        else:
            fallback = snapshot.last_price if (math.isfinite(snapshot.last_price) and snapshot.last_price > 0) else None
            if fallback is None:
                fallback = self.last_fair if self.last_fair is not None else 100.0
            mid_ref = fallback
            fair = fallback

        if not math.isfinite(fair) or fair <= 0:
            fair = self.last_fair if (self.last_fair is not None and math.isfinite(self.last_fair)) else 100.0
            mid_ref = fair

        # 2. Online EWMA volatility of mid-price returns.
        if self.last_mid is not None and self.last_mid > 0 and mid_ref > 0:
            ret = math.log(mid_ref / self.last_mid)
            if math.isfinite(ret):
                if not self._initialized_vol:
                    self.var_rel = ret * ret
                    self._initialized_vol = True
                else:
                    self.var_rel = self.vol_lambda * self.var_rel + (1.0 - self.vol_lambda) * (ret * ret)
                self.sigma_rel = math.sqrt(max(0.0, self.var_rel))
        self.sigma_px = self.sigma_rel * fair

        self.last_fair = fair
        self.last_mid = mid_ref

        # 3. Online dimensionless order-arrival decay k from own fill intensity.
        if quoted_sides > 0 and fair > 0:
            fill_obs = min(1.0, len(own_fills) / float(quoted_sides))
            self.ewma_fill_rate = (1.0 - self.k_alpha) * self.ewma_fill_rate + self.k_alpha * fill_obs
            if last_half_spread is not None and math.isfinite(last_half_spread) and last_half_spread > 0:
                hs_rel = last_half_spread / fair
                self.ewma_half_spread_rel = (1.0 - self.k_alpha) * self.ewma_half_spread_rel + self.k_alpha * hs_rel
            p_clamped = min(0.95, max(0.01, self.ewma_fill_rate))
            denom = max(self.tick_size / fair, self.ewma_half_spread_rel)
            k_inst = -math.log(p_clamped) / denom
            k_clamped = min(self.k_max, max(self.k_min, k_inst))
            self.k = (1.0 - self.k_alpha) * self.k + self.k_alpha * k_clamped

        return fair, mid_ref, self.sigma_px, self.k
