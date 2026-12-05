"""Online toxicity detection: O(1) OFI, VPIN buckets, and causal post-fill markouts."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from src.types import Fill


@dataclass(slots=True)
class ToxicityReading:
    """Blended toxicity metrics and directional toxic side."""

    toxicity: float
    ofi: float
    vpin: float
    markout_score: float
    toxic_side: str  # "BUY", "SELL", or "NONE"


class ToxicityDetector:
    """Computes strictly causal, O(1) incremental order-flow toxicity signals."""

    def __init__(
        self,
        agent_id: str,
        ofi_window: int = 40,
        vpin_buckets: int = 12,
        initial_bucket_vol: float = 25.0,
        markout_horizon: int = 5,
        w_ofi: float = 0.45,
        w_vpin: float = 0.30,
        w_markout: float = 0.25,
    ) -> None:
        self.agent_id = agent_id
        self.ofi_window = max(1, ofi_window)
        self.vpin_buckets = max(1, vpin_buckets)
        self.initial_bucket_vol = max(1.0, initial_bucket_vol)
        self.markout_horizon = max(1, markout_horizon)
        self.w_ofi = w_ofi
        self.w_vpin = w_vpin
        self.w_markout = w_markout
        self.reset()

    def reset(self) -> None:
        """Reset all rolling windows and markout trackers."""
        self._ofi_queue: deque[tuple[float, float]] = deque()
        self._ofi_signed_sum: float = 0.0
        self._ofi_abs_sum: float = 0.0

        self._bucket_vol: float = self.initial_bucket_vol
        self._ewma_tick_vol: float = self.initial_bucket_vol / 4.0
        self._cur_buy_vol: float = 0.0
        self._cur_sell_vol: float = 0.0
        self._vpin_queue: deque[float] = deque()
        self._vpin_sum: float = 0.0

        self._pending_markouts: deque[tuple[int, float, int]] = deque()
        self.resolved_markouts: deque[float] = deque(maxlen=1000)
        self._ewma_adverse: float = 0.0
        self._ewma_net_markout: float = 0.0
        self._last_toxic_dir: float = 0.0

    def update(
        self,
        timestamp: int,
        mid_ref: float,
        sigma_rel: float,
        recent_trades: list[Fill],
        own_fills: list[Fill],
    ) -> ToxicityReading:
        """Update OFI, VPIN, and causal post-fill markouts with O(1) amortized work."""
        # 1. Process market trades for OFI and VPIN.
        tick_vol = 0.0
        for fill in recent_trades:
            if not (math.isfinite(fill.price) and fill.size > 0):
                continue
            vol = float(fill.size)
            tick_vol += vol
            signed = vol if fill.aggressor_side == "BUY" else -vol

            # O(1) rolling OFI update
            if len(self._ofi_queue) >= self.ofi_window:
                old_signed, old_vol = self._ofi_queue.popleft()
                self._ofi_signed_sum -= old_signed
                self._ofi_abs_sum -= old_vol
            self._ofi_queue.append((signed, vol))
            self._ofi_signed_sum += signed
            self._ofi_abs_sum += vol

            # O(1) VPIN volume bucket accumulation
            rem = vol
            is_buy = fill.aggressor_side == "BUY"
            while rem > 0.0:
                cur_total = self._cur_buy_vol + self._cur_sell_vol
                needed = max(1e-6, self._bucket_vol - cur_total)
                take = min(rem, needed)
                if is_buy:
                    self._cur_buy_vol += take
                else:
                    self._cur_sell_vol += take
                rem -= take
                if self._cur_buy_vol + self._cur_sell_vol >= self._bucket_vol - 1e-9:
                    tot = self._cur_buy_vol + self._cur_sell_vol
                    imb = abs(self._cur_buy_vol - self._cur_sell_vol) / max(1e-9, tot)
                    if len(self._vpin_queue) >= self.vpin_buckets:
                        self._vpin_sum -= self._vpin_queue.popleft()
                    self._vpin_queue.append(imb)
                    self._vpin_sum += imb
                    self._cur_buy_vol = 0.0
                    self._cur_sell_vol = 0.0

        # Adapt bucket volume smoothly to recent market activity (no hardcoded regime table).
        if tick_vol > 0:
            self._ewma_tick_vol = 0.95 * self._ewma_tick_vol + 0.05 * tick_vol
            self._bucket_vol = max(5.0, self._ewma_tick_vol * 4.0)

        ofi = self._ofi_signed_sum / max(1e-9, self._ofi_abs_sum)
        ofi = max(-1.0, min(1.0, ofi))
        ofi_score = abs(ofi)

        if self._vpin_queue:
            vpin = self._vpin_sum / len(self._vpin_queue)
        else:
            cur_tot = self._cur_buy_vol + self._cur_sell_vol
            vpin = abs(self._cur_buy_vol - self._cur_sell_vol) / cur_tot if cur_tot > 0 else 0.0
        vpin = max(0.0, min(1.0, vpin))

        # 2. Register new own fills for future causal markout resolution.
        for fill in own_fills:
            if not (math.isfinite(fill.price) and fill.price > 0 and fill.size > 0):
                continue
            if fill.taker_id == self.agent_id:
                side = 1 if fill.aggressor_side == "BUY" else -1
            elif fill.maker_id == self.agent_id:
                side = 1 if fill.aggressor_side == "SELL" else -1
            else:
                continue
            self._pending_markouts.append((fill.timestamp + self.markout_horizon, fill.price, side))

        # 3. Resolve matured markouts (strictly causal: resolve_tick <= timestamp).
        if math.isfinite(mid_ref) and mid_ref > 0:
            while self._pending_markouts and self._pending_markouts[0][0] <= timestamp:
                _, fill_px, side = self._pending_markouts.popleft()
                mk = side * (mid_ref - fill_px) / fill_px
                if math.isfinite(mk):
                    self.resolved_markouts.append(mk)
                    adverse = max(0.0, -mk)
                    self._ewma_adverse = 0.80 * self._ewma_adverse + 0.20 * adverse
                    self._ewma_net_markout = 0.85 * self._ewma_net_markout + 0.15 * mk
                    if adverse > 0:
                        # Picked off on BUY fill (side=+1) => market fell => SELL flow toxic (-1).
                        # Picked off on SELL fill (side=-1) => market rose => BUY flow toxic (+1).
                        self._last_toxic_dir = -float(side)

        # Normalize adverse markout against current volatility scale.
        vol_scale = max(0.0005, 2.2 * max(0.0, sigma_rel))
        markout_score = max(0.0, min(1.0, self._ewma_adverse / vol_scale))

        # 4. Blend into overall toxicity in [0, 1].
        w_sum = max(1e-9, self.w_ofi + self.w_vpin + self.w_markout)
        raw_tox = (self.w_ofi * ofi_score + self.w_vpin * vpin + self.w_markout * markout_score) / w_sum
        toxicity = max(0.0, min(1.0, raw_tox))

        if ofi > 0.15:
            toxic_side = "BUY"
        elif ofi < -0.15:
            toxic_side = "SELL"
        elif self._last_toxic_dir > 0 and markout_score > 0.25:
            toxic_side = "BUY"
        elif self._last_toxic_dir < 0 and markout_score > 0.25:
            toxic_side = "SELL"
        else:
            toxic_side = "NONE"

        return ToxicityReading(
            toxicity=toxicity,
            ofi=ofi,
            vpin=vpin,
            markout_score=markout_score,
            toxic_side=toxic_side,
        )
