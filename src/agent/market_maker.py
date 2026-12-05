"""Adversarial Market-Making Agent (7-step Avellaneda-Stoikov + Toxicity + Risk) and baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.agent.estimators import OnlineEstimators
from src.agent.risk import RiskConfig, RiskManager
from src.agent.toxicity import ToxicityDetector, ToxicityReading
from src.types import Fill, MarketSnapshot, QuoteAction


@dataclass(slots=True)
class AgentConfig:
    """Explicit configuration parameters for the adaptive market-making agent."""

    agent_id: str = "yubi_mm"
    tick_size: float = 0.01
    base_size: int = 8
    min_size: int = 1
    max_inv: int = 50
    max_drawdown: float = 500.0
    max_stale_ticks: int = 5
    max_feed_lag: float = 2.0

    # Avellaneda-Stoikov parameters (dimensionless / receding-horizon)
    gamma_base: float = 8.0
    gamma_vol_scale: float = 0.8
    ref_sigma_rel: float = 0.001
    horizon_tau: float = 5.0
    vol_lambda: float = 0.94
    k_alpha: float = 0.08
    initial_k: float = 6000.0

    # Toxicity & reaction parameters
    use_toxicity: bool = True
    ofi_window: int = 40
    vpin_buckets: int = 12
    markout_horizon: int = 5
    w_ofi: float = 0.45
    w_vpin: float = 0.30
    w_markout: float = 0.25
    spread_tox_mult: float = 2.4     # parameter `a` in spread = base_spread * (1 + a * toxicity)
    size_tox_mult: float = 0.70      # parameter `b` in size = base_size * (1 - b * toxicity)
    skew_tox_mult: float = 0.65      # extra directional skew against toxic side
    hard_tox_threshold: float = 0.58
    cooldown_ticks: int = 4


class AdversarialMarketMaker:
    """Adaptive market maker combining microprice, EWMA vol, AS core, toxicity reaction, and hard risk."""

    def __init__(self, cfg: AgentConfig | None = None) -> None:
        self.cfg = cfg or AgentConfig()
        self.agent_id = self.cfg.agent_id
        self.estimators = OnlineEstimators(
            tick_size=self.cfg.tick_size,
            vol_lambda=self.cfg.vol_lambda,
            k_alpha=self.cfg.k_alpha,
            initial_k=self.cfg.initial_k,
        )
        self.toxicity_detector = ToxicityDetector(
            agent_id=self.agent_id,
            ofi_window=self.cfg.ofi_window,
            vpin_buckets=self.cfg.vpin_buckets,
            markout_horizon=self.cfg.markout_horizon,
            w_ofi=self.cfg.w_ofi,
            w_vpin=self.cfg.w_vpin,
            w_markout=self.cfg.w_markout,
        )
        self.risk = RiskManager(
            RiskConfig(
                max_inv=self.cfg.max_inv,
                min_size=self.cfg.min_size,
                tick_size=self.cfg.tick_size,
                max_drawdown=self.cfg.max_drawdown,
                max_stale_ticks=self.cfg.max_stale_ticks,
                max_feed_lag=self.cfg.max_feed_lag,
            )
        )
        self.reset()

    def reset(self) -> None:
        """Reset all stateful components for a clean episode."""
        self.estimators.reset()
        self.toxicity_detector.reset()
        self.risk.reset()
        self._last_quoted_sides: int = 0
        self._last_half_spread: float | None = None
        self._cooldown_buy_rem: int = 0   # cooldown for pulling BID (toxic SELL flow)
        self._cooldown_sell_rem: int = 0  # cooldown for pulling ASK (toxic BUY flow)

    def effective_gamma(self, sigma_rel: float) -> float:
        """Scale risk aversion gamma smoothly with realized volatility."""
        ratio = max(0.0, sigma_rel) / max(1e-6, self.cfg.ref_sigma_rel)
        gamma = self.cfg.gamma_base * (1.0 + self.cfg.gamma_vol_scale * min(5.0, ratio))
        return max(1.0, min(80.0, gamma))

    def compute_reaction(
        self,
        base_spread: float,
        toxicity: float,
        toxic_side: str,
    ) -> tuple[float, float, int]:
        """Compute spread, directional skew, and quote size from toxicity in [0, 1]."""
        tox = max(0.0, min(1.0, toxicity))
        spread = base_spread * (1.0 + self.cfg.spread_tox_mult * tox)
        tox_dir = 1.0 if toxic_side == "BUY" else (-1.0 if toxic_side == "SELL" else 0.0)
        skew = self.cfg.skew_tox_mult * spread * tox * tox_dir
        raw_sz = round(self.cfg.base_size * (1.0 - self.cfg.size_tox_mult * tox))
        size = max(self.cfg.min_size, int(raw_sz))
        return spread, skew, size

    def on_tick(
        self,
        snapshot: MarketSnapshot,
        inventory: int,
        cash: float,
        own_fills: list[Fill],
    ) -> QuoteAction:
        """Compute risk-guarded bid/ask quotes for the current market snapshot."""
        # Step 1, 2, 7: Microprice fair value, EWMA volatility, and online arrival decay k.
        fair, mid_ref, sigma_px, k_dim = self.estimators.update(
            snapshot=snapshot,
            own_fills=own_fills,
            quoted_sides=self._last_quoted_sides,
            last_half_spread=self._last_half_spread,
        )
        sigma_rel = self.estimators.sigma_rel
        gamma = self.effective_gamma(sigma_rel)
        tau = max(1.0, self.cfg.horizon_tau)

        # Step 3: Avellaneda-Stoikov reservation price & optimal half-spread (scale-invariant).
        skew_rel = inventory * gamma * (sigma_rel ** 2) * tau
        # Bound extreme reservation skew softly so quotes stay sensible even at high vol.
        skew_rel = max(-0.02, min(0.02, skew_rel))
        r = fair * (1.0 - skew_rel)

        delta_rel = 0.5 * (gamma * (sigma_rel ** 2) * tau + (2.0 / gamma) * math.log(1.0 + gamma / k_dim))
        base_half_spread = max(self.cfg.tick_size, fair * delta_rel)
        base_spread = 2.0 * base_half_spread

        # Step 4: Toxicity signals (OFI, VPIN, causal post-fill markout).
        tox_reading: ToxicityReading = self.toxicity_detector.update(
            timestamp=snapshot.timestamp,
            mid_ref=mid_ref,
            sigma_rel=sigma_rel,
            recent_trades=snapshot.recent_trades,
            own_fills=own_fills,
        )

        # Step 5: Reaction policy (or bypassed when ablation turns toxicity OFF).
        reason = "OK"
        if self.cfg.use_toxicity:
            spread, tox_skew, q_size = self.compute_reaction(
                base_spread=base_spread,
                toxicity=tox_reading.toxicity,
                toxic_side=tox_reading.toxic_side,
            )
            center = r + tox_skew
            half_spread = 0.5 * spread
            raw_bid: float | None = center - half_spread
            raw_ask: float | None = center + half_spread
            bid_sz = q_size
            ask_sz = q_size

            # Cooldown pull on the toxic side when toxicity exceeds hard_threshold.
            if tox_reading.toxicity > self.cfg.hard_tox_threshold:
                if tox_reading.toxic_side == "BUY":
                    self._cooldown_sell_rem = max(self._cooldown_sell_rem, self.cfg.cooldown_ticks)
                elif tox_reading.toxic_side == "SELL":
                    self._cooldown_buy_rem = max(self._cooldown_buy_rem, self.cfg.cooldown_ticks)

            if self._cooldown_sell_rem > 0:
                raw_ask = None
                ask_sz = 0
                self._cooldown_sell_rem -= 1
                reason = "TOXIC_PULL_ASK"
            if self._cooldown_buy_rem > 0:
                raw_bid = None
                bid_sz = 0
                self._cooldown_buy_rem -= 1
                reason = "TOXIC_PULL_BID" if reason == "OK" else "TOXIC_PULL_BOTH"
        else:
            spread = base_spread
            half_spread = base_half_spread
            raw_bid = r - half_spread
            raw_ask = r + half_spread
            bid_sz = self.cfg.base_size
            ask_sz = self.cfg.base_size

        # Step 6: Hard risk layer overrides everything.
        mark_px = mid_ref if (math.isfinite(mid_ref) and mid_ref > 0) else fair
        pnl = cash + inventory * mark_px if math.isfinite(cash) else 0.0

        bid_px, bid_sz, ask_px, ask_sz, final_reason = self.risk.apply(
            timestamp=snapshot.timestamp,
            feed_time=snapshot.feed_time,
            fair=fair,
            inventory=inventory,
            pnl=pnl,
            raw_bid_px=raw_bid,
            raw_bid_sz=bid_sz,
            raw_ask_px=raw_ask,
            raw_ask_sz=ask_sz,
            reason=reason,
        )

        # Update tracking for online k estimation next tick.
        quoted_sides = (1 if (bid_px is not None and bid_sz > 0) else 0) + (
            1 if (ask_px is not None and ask_sz > 0) else 0
        )
        self._last_quoted_sides = quoted_sides
        if bid_px is not None and ask_px is not None:
            self._last_half_spread = 0.5 * (ask_px - bid_px)
        else:
            self._last_half_spread = half_spread

        return QuoteAction(
            bid_price=bid_px,
            bid_size=bid_sz,
            ask_price=ask_px,
            ask_size=ask_sz,
            reason=final_reason,
            diagnostics={
                "fair": fair,
                "reservation": r,
                "delta": half_spread,
                "spread": spread,
                "sigma": sigma_px,
                "sigma_rel": sigma_rel,
                "gamma": gamma,
                "k": k_dim,
                "toxicity": tox_reading.toxicity,
                "ofi": tox_reading.ofi,
                "vpin": tox_reading.vpin,
                "markout_score": tox_reading.markout_score,
            },
        )


class PlainASMarketMaker(AdversarialMarketMaker):
    """Plain Avellaneda-Stoikov baseline with toxicity reaction disabled (for ablation)."""

    def __init__(self, cfg: AgentConfig | None = None) -> None:
        base_cfg = cfg or AgentConfig(agent_id="plain_as")
        base_cfg.use_toxicity = False
        super().__init__(base_cfg)


class NaiveMarketMaker:
    """Naive fixed-spread around mid-price baseline with basic inventory hard cutoff."""

    def __init__(
        self,
        agent_id: str = "naive_mm",
        tick_size: float = 0.01,
        half_spread_ticks: int = 2,
        quote_size: int = 8,
        max_inv: int = 50,
    ) -> None:
        self.agent_id = agent_id
        self.tick_size = tick_size
        self.half_spread = half_spread_ticks * tick_size
        self.quote_size = quote_size
        self.risk = RiskManager(
            RiskConfig(
                max_inv=max_inv,
                min_size=1,
                tick_size=tick_size,
                max_drawdown=1e9,
                max_stale_ticks=1000,
                max_feed_lag=1e9,
            )
        )
        self.last_mid: float = 100.0

    def reset(self) -> None:
        self.risk.reset()
        self.last_mid = 100.0

    def on_tick(
        self,
        snapshot: MarketSnapshot,
        inventory: int,
        cash: float,
        own_fills: list[Fill],
    ) -> QuoteAction:
        mid = snapshot.mid_price
        if mid is None or not math.isfinite(mid) or mid <= 0:
            if snapshot.bids and snapshot.asks:
                mid = 0.5 * (snapshot.bids[0][0] + snapshot.asks[0][0])
            elif math.isfinite(snapshot.last_price) and snapshot.last_price > 0:
                mid = snapshot.last_price
            else:
                mid = self.last_mid
        self.last_mid = mid

        raw_bid = mid - self.half_spread
        raw_ask = mid + self.half_spread
        pnl = cash + inventory * mid
        bid_px, bid_sz, ask_px, ask_sz, reason = self.risk.apply(
            timestamp=snapshot.timestamp,
            feed_time=snapshot.feed_time,
            fair=mid,
            inventory=inventory,
            pnl=pnl,
            raw_bid_px=raw_bid,
            raw_bid_sz=self.quote_size,
            raw_ask_px=raw_ask,
            raw_ask_sz=self.quote_size,
            reason="OK",
        )
        return QuoteAction(
            bid_price=bid_px,
            bid_size=bid_sz,
            ask_price=ask_px,
            ask_size=ask_sz,
            reason=reason,
            diagnostics={"fair": mid, "spread": 2.0 * self.half_spread},
        )
