"""Deterministic event-driven market simulator and scenario generator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.sim.order_book import OrderBook
from src.sim.participants import (
    InformedTrader,
    MomentumSniper,
    NoiseTrader,
    ParticipantConfig,
    QuotingAgent,
    Spoofer,
)
from src.types import Fill, MarketSnapshot, QuoteAction, Side


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Parameters defining a market regime scenario."""

    name: str
    description: str
    sigma_per_tick: float
    jump_pct: float = 0.0
    jump_tick: int = -1
    burst_start: int = -1
    burst_end: int = -1
    half_spread_ticks: int = 2
    informed_trigger_rel: float = 0.0018
    participants: ParticipantConfig = field(default_factory=ParticipantConfig)


SCENARIOS: dict[str, ScenarioConfig] = {
    "calm": ScenarioConfig(
        name="calm",
        description="Low volatility, balanced Poisson noise flow, mild informed presence.",
        sigma_per_tick=0.0006,
        half_spread_ticks=2,
        informed_trigger_rel=0.0020,
        participants=ParticipantConfig(
            noise_arrival_rate=2.6,
            noise_passive_levels=3,
            noise_passive_size=14,
            informed_prob=0.25,
            informed_size=5,
            sniper_prob=0.25,
            sniper_size=4,
            spoofer_prob=0.05,
        ),
    ),
    "high_vol": ScenarioConfig(
        name="high_vol",
        description="Elevated volatility (3.5x calm) with frequent swings and heavy order flow.",
        sigma_per_tick=0.0021,
        half_spread_ticks=3,
        informed_trigger_rel=0.0032,
        participants=ParticipantConfig(
            noise_arrival_rate=3.4,
            noise_passive_levels=3,
            noise_passive_size=12,
            informed_prob=0.45,
            informed_size=8,
            sniper_prob=0.55,
            sniper_size=7,
            spoofer_prob=0.15,
        ),
    ),
    "flash_jump": ScenarioConfig(
        name="flash_jump",
        description="Sudden +/-3% fundamental price jump mid-episode with pre-jump informed sniping.",
        sigma_per_tick=0.0008,
        jump_pct=0.03,
        jump_tick=180,
        half_spread_ticks=2,
        informed_trigger_rel=0.0022,
        participants=ParticipantConfig(
            noise_arrival_rate=2.4,
            noise_passive_levels=3,
            noise_passive_size=12,
            informed_prob=0.75,
            informed_size=12,
            sniper_prob=0.75,
            sniper_size=10,
            spoofer_prob=0.10,
        ),
    ),
    "toxic_burst": ScenarioConfig(
        name="toxic_burst",
        description="Sustained one-sided toxic informed order flow burst over a concentrated window.",
        sigma_per_tick=0.0009,
        burst_start=120,
        burst_end=210,
        half_spread_ticks=2,
        informed_trigger_rel=0.0016,
        participants=ParticipantConfig(
            noise_arrival_rate=2.0,
            noise_passive_levels=3,
            noise_passive_size=12,
            informed_prob=0.80,
            informed_size=10,
            sniper_prob=0.50,
            sniper_size=6,
            spoofer_prob=0.12,
        ),
    ),
    "thin_liquidity": ScenarioConfig(
        name="thin_liquidity",
        description="Sparse background book, wider spreads, active spoofing and sniping.",
        sigma_per_tick=0.0013,
        half_spread_ticks=5,
        informed_trigger_rel=0.0024,
        participants=ParticipantConfig(
            noise_arrival_rate=1.6,
            noise_passive_levels=2,
            noise_passive_size=5,
            informed_prob=0.45,
            informed_size=7,
            sniper_prob=0.55,
            sniper_size=6,
            spoofer_prob=0.35,
            spoofer_size=150,
        ),
    ),
}


@dataclass(slots=True)
class AgentLedger:
    """Tracks exact cash, inventory, fills, and latency for a simulated quoting agent."""

    agent: QuotingAgent
    cash: float = 0.0
    inventory: int = 0
    pending_fills: list[Fill] = field(default_factory=list)
    all_fills: list[Fill] = field(default_factory=list)
    latencies_us: list[float] = field(default_factory=list)
    quoted_ticks: int = 0
    two_sided_ticks: int = 0

    def apply_fill(self, fill: Fill) -> None:
        """Update cash and inventory from a fill involving this agent."""
        is_maker = fill.maker_id == self.agent.agent_id
        is_taker = fill.taker_id == self.agent.agent_id
        if not (is_maker or is_taker):
            return
        if is_maker and is_taker:
            raise AssertionError(f"Self-trade detected for {self.agent.agent_id}: {fill}")

        # Determine agent's execution side.
        if is_taker:
            agent_bought = fill.aggressor_side == "BUY"
        else:
            # Maker is passive opposite of aggressor.
            agent_bought = fill.aggressor_side == "SELL"

        notional = fill.price * fill.size
        if agent_bought:
            self.cash -= notional
            self.inventory += fill.size
        else:
            self.cash += notional
            self.inventory -= fill.size

        self.pending_fills.append(fill)
        self.all_fills.append(fill)


@dataclass(slots=True)
class SimulationTrace:
    """Full tick-by-tick output of a simulation episode for primary agent."""

    scenario: str
    seed: int
    n_ticks: int
    timestamps: list[int]
    fundamentals: list[float]
    mids: list[float]
    fairs: list[float]
    bid_prices: list[float | None]
    ask_prices: list[float | None]
    bid_sizes: list[int]
    ask_sizes: list[int]
    inventories: list[int]
    cashes: list[float]
    pnls: list[float]
    drawdowns: list[float]
    toxicities: list[float]
    ofis: list[float]
    vpins: list[float]
    markout_scores: list[float]
    sigmas: list[float]
    spreads: list[float]
    reasons: list[str]
    risk_events: list[tuple[int, str]]
    fills: list[Fill]
    all_trades: list[Fill]
    latencies_us: list[float]
    quoted_ticks: int
    two_sided_ticks: int
    depth_snapshots: list[tuple[int, list[tuple[float, int]], list[tuple[float, int]]]]
    competitor_pnls: list[float] = field(default_factory=list)
    competitor_inventories: list[int] = field(default_factory=list)


@dataclass(slots=True)
class TournamentResult:
    """Head-to-head multi-agent shared-order-book tournament results."""

    scenario: str
    seed: int
    n_ticks: int
    timestamps: list[int]
    mids: list[float]
    pnl_series: dict[str, list[float]]
    inv_series: dict[str, list[int]]
    fill_counts: dict[str, int]
    latencies_us: dict[str, list[float]]


class SimulationEngine:
    """Runs deterministic multi-participant limit-order-book market episodes."""

    def __init__(
        self,
        tick_size: float = 0.01,
        initial_price: float = 100.0,
        lookahead_ticks: int = 4,
    ) -> None:
        self.tick_size = tick_size
        self.initial_price = initial_price
        self.lookahead_ticks = lookahead_ticks

    def _generate_fundamental_path(
        self,
        cfg: ScenarioConfig,
        n_ticks: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        total = n_ticks + self.lookahead_ticks + 2
        path = np.empty(total, dtype=np.float64)
        path[0] = self.initial_price
        jump_sign = 1.0 if rng.random() < 0.5 else -1.0
        burst_sign = 1.0 if rng.random() < 0.5 else -1.0

        for t in range(1, total):
            ret = rng.normal(0.0, cfg.sigma_per_tick)
            if cfg.jump_tick > 0 and t == cfg.jump_tick:
                ret += jump_sign * cfg.jump_pct
            if cfg.burst_start >= 0 and cfg.burst_start <= t <= cfg.burst_end:
                # Subtle persistent drift during toxic burst so informed flow is genuinely predictive.
                ret += burst_sign * (0.35 * cfg.sigma_per_tick)
            path[t] = max(self.tick_size * 10, path[t - 1] * np.exp(ret))
        return path

    def run(
        self,
        agent: QuotingAgent,
        scenario_name: str = "calm",
        seed: int = 42,
        n_ticks: int = 400,
        competitor: QuotingAgent | None = None,
        adversary_mode: str = "all",
        record_depth_every: int = 5,
    ) -> SimulationTrace:
        """Execute a full deterministic simulation episode."""
        if scenario_name not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario_name}'. Valid: {list(SCENARIOS)}")
        cfg = SCENARIOS[scenario_name]
        rng = np.random.Generator(np.random.PCG64(seed))

        agent.reset()
        if competitor is not None:
            competitor.reset()

        book = OrderBook(tick_size=self.tick_size)
        fundamental_path = self._generate_fundamental_path(cfg, n_ticks, rng)

        noise = NoiseTrader("noise", cfg.participants)
        informed = InformedTrader("informed", cfg.participants)
        sniper = MomentumSniper("sniper", cfg.participants)
        spoofer = Spoofer("spoofer", cfg.participants)

        primary_ledger = AgentLedger(agent=agent)
        ledgers: dict[str, AgentLedger] = {agent.agent_id: primary_ledger}
        if competitor is not None:
            ledgers[competitor.agent_id] = AgentLedger(agent=competitor)

        # Seed initial book depth.
        noise.replenish_book(book, float(fundamental_path[0]), cfg.half_spread_ticks, rng, timestamp=0)
        book.last_price = float(fundamental_path[0])

        # Trace storage
        timestamps: list[int] = []
        fundamentals: list[float] = []
        mids: list[float] = []
        fairs: list[float] = []
        bid_prices: list[float | None] = []
        ask_prices: list[float | None] = []
        bid_sizes: list[int] = []
        ask_sizes: list[int] = []
        inventories: list[int] = []
        cashes: list[float] = []
        pnls: list[float] = []
        drawdowns: list[float] = []
        toxicities: list[float] = []
        ofis: list[float] = []
        vpins: list[float] = []
        markout_scores: list[float] = []
        sigmas: list[float] = []
        spreads: list[float] = []
        reasons: list[str] = []
        risk_events: list[tuple[int, str]] = []
        all_trades: list[Fill] = []
        depth_snapshots: list[tuple[int, list[tuple[float, int]], list[tuple[float, int]]]] = []
        comp_pnls: list[float] = []
        comp_invs: list[int] = []

        recent_trades: list[Fill] = []
        peak_pnl = 0.0
        prev_reason = "OK"

        # Determine burst direction for toxic_burst scenario from path drift.
        burst_side: Side | None = None
        if cfg.burst_start >= 0 and cfg.burst_end > cfg.burst_start:
            drift = fundamental_path[cfg.burst_end] - fundamental_path[cfg.burst_start]
            burst_side = "BUY" if drift >= 0 else "SELL"

        for t in range(n_ticks):
            s_now = float(fundamental_path[t])
            s_prev = float(fundamental_path[max(0, t - 1)])
            s_future = float(fundamental_path[min(len(fundamental_path) - 1, t + self.lookahead_ticks)])

            # Cancel agents' prior quotes before rebuilding background depth so rebuild does not pick off stale quotes.
            for aid in ledgers:
                book.cancel_agent_orders(aid)

            # 1. Refresh background liquidity around current fundamental.
            replenish_fills = noise.replenish_book(book, s_now, cfg.half_spread_ticks, rng, timestamp=t)
            for fl in replenish_fills:
                for ledger in ledgers.values():
                    ledger.apply_fill(fl)
            recent_trades.extend(replenish_fills)
            all_trades.extend(replenish_fills)

            # 2. Optional spoofing layer visible in the snapshot.
            if adversary_mode in ("all", "spoofer"):
                spoof_fills = spoofer.post_spoof(book, s_now, rng, timestamp=t)
                for fl in spoof_fills:
                    for ledger in ledgers.values():
                        ledger.apply_fill(fl)
                recent_trades.extend(spoof_fills)
                all_trades.extend(spoof_fills)

            # 3. Build market snapshot for agents.
            bids_l2, asks_l2 = book.get_l2_snapshot(depth=10)
            mid_now = book.mid_price()
            snap = MarketSnapshot(
                timestamp=t,
                feed_time=float(t),
                bids=bids_l2,
                asks=asks_l2,
                recent_trades=list(recent_trades),
                last_price=book.last_price if book.last_price > 0 else s_now,
                mid_price=mid_now,
            )
            recent_trades.clear()

            # 4. Query quoting agents and measure decision latency.
            actions: dict[str, QuoteAction] = {}
            for aid, ledger in ledgers.items():
                own_fills = list(ledger.pending_fills)
                ledger.pending_fills.clear()
                t0 = time.perf_counter_ns()
                act = ledger.agent.on_tick(snap, ledger.inventory, ledger.cash, own_fills)
                dt_us = (time.perf_counter_ns() - t0) / 1000.0
                ledger.latencies_us.append(dt_us)
                actions[aid] = act

                if act.bid_price is not None and act.bid_size > 0:
                    ledger.quoted_ticks += 1
                if act.ask_price is not None and act.ask_size > 0:
                    ledger.quoted_ticks += 1
                if (
                    act.bid_price is not None
                    and act.bid_size > 0
                    and act.ask_price is not None
                    and act.ask_size > 0
                ):
                    ledger.two_sided_ticks += 1

            # 5. Apply agent quote updates to order book.
            tick_fills: list[Fill] = []
            for aid, act in actions.items():
                q_fills = book.replace_agent_quotes(
                    agent_id=aid,
                    bid_price=act.bid_price,
                    bid_size=act.bid_size,
                    ask_price=act.ask_price,
                    ask_size=act.ask_size,
                    timestamp=t,
                )
                tick_fills.extend(q_fills)

            # 6. Spoofer cancels deceptive orders before aggressive flow hits.
            if adversary_mode in ("all", "spoofer"):
                spoofer.clear(book)

            # 7. Adversarial & noise order arrivals.
            if adversary_mode in ("all", "informed"):
                forced: Side | None = None
                if cfg.burst_start >= 0 and cfg.burst_start <= t <= cfg.burst_end:
                    forced = burst_side
                tick_fills.extend(
                    informed.step(
                        book,
                        current_fundamental=s_now,
                        future_fundamental=s_future,
                        trigger_rel=cfg.informed_trigger_rel,
                        rng=rng,
                        timestamp=t,
                        forced_side=forced,
                    )
                )

            if adversary_mode in ("all", "sniper"):
                tick_fills.extend(sniper.step(book, s_now, s_prev, rng, timestamp=t))

            # Noise flow always present as baseline profit/volume source.
            tick_fills.extend(noise.step(book, s_now, rng, timestamp=t))

            # 8. Settle fills into ledgers.
            for fl in tick_fills:
                for ledger in ledgers.values():
                    ledger.apply_fill(fl)
            recent_trades.extend(tick_fills)
            all_trades.extend(tick_fills)

            # 9. Mark-to-market accounting identity: pnl == cash + inventory * mark.
            mark_px = book.mid_price()
            if mark_px is None:
                mark_px = s_now
            pnl_now = primary_ledger.cash + primary_ledger.inventory * mark_px
            peak_pnl = max(peak_pnl, pnl_now)
            dd_now = pnl_now - peak_pnl

            p_act = actions[agent.agent_id]
            diag = p_act.diagnostics

            timestamps.append(t)
            fundamentals.append(s_now)
            mids.append(mark_px)
            fairs.append(diag.get("fair", mark_px))
            bid_prices.append(p_act.bid_price)
            ask_prices.append(p_act.ask_price)
            bid_sizes.append(p_act.bid_size)
            ask_sizes.append(p_act.ask_size)
            inventories.append(primary_ledger.inventory)
            cashes.append(primary_ledger.cash)
            pnls.append(pnl_now)
            drawdowns.append(dd_now)
            toxicities.append(diag.get("toxicity", 0.0))
            ofis.append(diag.get("ofi", 0.0))
            vpins.append(diag.get("vpin", 0.0))
            markout_scores.append(diag.get("markout_score", 0.0))
            sigmas.append(diag.get("sigma", 0.0))
            spreads.append(
                (p_act.ask_price - p_act.bid_price)
                if (p_act.bid_price is not None and p_act.ask_price is not None)
                else diag.get("spread", 0.0)
            )
            reasons.append(p_act.reason)
            if p_act.reason != "OK" and p_act.reason != prev_reason:
                risk_events.append((t, p_act.reason))
            elif p_act.reason == "OK" and prev_reason != "OK":
                risk_events.append((t, "RECOVERED"))
            prev_reason = p_act.reason

            if record_depth_every > 0 and t % record_depth_every == 0:
                b_snap, a_snap = book.get_l2_snapshot(depth=6)
                depth_snapshots.append((t, b_snap, a_snap))

            if competitor is not None:
                c_ledger = ledgers[competitor.agent_id]
                comp_pnls.append(c_ledger.cash + c_ledger.inventory * mark_px)
                comp_invs.append(c_ledger.inventory)

        return SimulationTrace(
            scenario=scenario_name,
            seed=seed,
            n_ticks=n_ticks,
            timestamps=timestamps,
            fundamentals=fundamentals,
            mids=mids,
            fairs=fairs,
            bid_prices=bid_prices,
            ask_prices=ask_prices,
            bid_sizes=bid_sizes,
            ask_sizes=ask_sizes,
            inventories=inventories,
            cashes=cashes,
            pnls=pnls,
            drawdowns=drawdowns,
            toxicities=toxicities,
            ofis=ofis,
            vpins=vpins,
            markout_scores=markout_scores,
            sigmas=sigmas,
            spreads=spreads,
            reasons=reasons,
            risk_events=risk_events,
            fills=primary_ledger.all_fills,
            all_trades=all_trades,
            latencies_us=primary_ledger.latencies_us,
            quoted_ticks=primary_ledger.quoted_ticks,
            two_sided_ticks=primary_ledger.two_sided_ticks,
            depth_snapshots=depth_snapshots,
            competitor_pnls=comp_pnls,
            competitor_inventories=comp_invs,
        )

    def run_tournament(
        self,
        agents: list[QuotingAgent],
        scenario_name: str = "flash_jump",
        seed: int = 42,
        n_ticks: int = 350,
        adversary_mode: str = "all",
    ) -> TournamentResult:
        """Run multiple market-making agents head-to-head in the same shared OrderBook."""
        if scenario_name not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario_name}'. Valid: {list(SCENARIOS)}")
        if not agents:
            raise ValueError("Tournament requires at least one quoting agent.")

        cfg = SCENARIOS[scenario_name]
        rng = np.random.Generator(np.random.PCG64(seed))
        book = OrderBook(tick_size=self.tick_size)
        fundamental_path = self._generate_fundamental_path(cfg, n_ticks, rng)

        noise = NoiseTrader("noise", cfg.participants)
        informed = InformedTrader("informed", cfg.participants)
        sniper = MomentumSniper("sniper", cfg.participants)
        spoofer = Spoofer("spoofer", cfg.participants)

        ledgers: dict[str, AgentLedger] = {}
        for ag in agents:
            ag.reset()
            if ag.agent_id in ledgers:
                raise ValueError(f"Duplicate agent_id in tournament: {ag.agent_id}")
            ledgers[ag.agent_id] = AgentLedger(agent=ag)

        noise.replenish_book(book, float(fundamental_path[0]), cfg.half_spread_ticks, rng, timestamp=0)
        book.last_price = float(fundamental_path[0])

        timestamps: list[int] = []
        mids: list[float] = []
        pnl_series: dict[str, list[float]] = {ag.agent_id: [] for ag in agents}
        inv_series: dict[str, list[int]] = {ag.agent_id: [] for ag in agents}
        recent_trades: list[Fill] = []

        burst_side: Side | None = None
        if cfg.burst_start >= 0 and cfg.burst_end > cfg.burst_start:
            drift = fundamental_path[cfg.burst_end] - fundamental_path[cfg.burst_start]
            burst_side = "BUY" if drift >= 0 else "SELL"

        for t in range(n_ticks):
            s_now = float(fundamental_path[t])
            s_prev = float(fundamental_path[max(0, t - 1)])
            s_future = float(fundamental_path[min(len(fundamental_path) - 1, t + self.lookahead_ticks)])

            for aid in ledgers:
                book.cancel_agent_orders(aid)

            rep_fills = noise.replenish_book(book, s_now, cfg.half_spread_ticks, rng, timestamp=t)
            for fl in rep_fills:
                for ledger in ledgers.values():
                    ledger.apply_fill(fl)
            recent_trades.extend(rep_fills)

            if adversary_mode in ("all", "spoofer"):
                sp_fills = spoofer.post_spoof(book, s_now, rng, timestamp=t)
                for fl in sp_fills:
                    for ledger in ledgers.values():
                        ledger.apply_fill(fl)
                recent_trades.extend(sp_fills)

            bids_l2, asks_l2 = book.get_l2_snapshot(depth=10)
            snap = MarketSnapshot(
                timestamp=t,
                feed_time=float(t),
                bids=bids_l2,
                asks=asks_l2,
                recent_trades=list(recent_trades),
                last_price=book.last_price if book.last_price > 0 else s_now,
                mid_price=book.mid_price(),
            )
            recent_trades.clear()

            # Rotate submission order each tick so no single bot gets permanent time-priority bias.
            ordered_ids = list(ledgers.keys())
            shift = t % len(ordered_ids)
            ordered_ids = ordered_ids[shift:] + ordered_ids[:shift]

            actions: dict[str, QuoteAction] = {}
            for aid in ordered_ids:
                ledger = ledgers[aid]
                own_fills = list(ledger.pending_fills)
                ledger.pending_fills.clear()
                t0 = time.perf_counter_ns()
                actions[aid] = ledger.agent.on_tick(snap, ledger.inventory, ledger.cash, own_fills)
                ledger.latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)

            tick_fills: list[Fill] = []
            for aid in ordered_ids:
                act = actions[aid]
                tick_fills.extend(
                    book.replace_agent_quotes(
                        agent_id=aid,
                        bid_price=act.bid_price,
                        bid_size=act.bid_size,
                        ask_price=act.ask_price,
                        ask_size=act.ask_size,
                        timestamp=t,
                    )
                )

            if adversary_mode in ("all", "spoofer"):
                spoofer.clear(book)

            if adversary_mode in ("all", "informed"):
                forced = burst_side if (cfg.burst_start >= 0 and cfg.burst_start <= t <= cfg.burst_end) else None
                tick_fills.extend(
                    informed.step(
                        book,
                        current_fundamental=s_now,
                        future_fundamental=s_future,
                        trigger_rel=cfg.informed_trigger_rel,
                        rng=rng,
                        timestamp=t,
                        forced_side=forced,
                    )
                )

            if adversary_mode in ("all", "sniper"):
                tick_fills.extend(sniper.step(book, s_now, s_prev, rng, timestamp=t))

            tick_fills.extend(noise.step(book, s_now, rng, timestamp=t))

            for fl in tick_fills:
                for ledger in ledgers.values():
                    ledger.apply_fill(fl)
            recent_trades.extend(tick_fills)

            mark_px = book.mid_price() or s_now
            timestamps.append(t)
            mids.append(mark_px)
            for aid, ledger in ledgers.items():
                pnl_series[aid].append(ledger.cash + ledger.inventory * mark_px)
                inv_series[aid].append(ledger.inventory)

        return TournamentResult(
            scenario=scenario_name,
            seed=seed,
            n_ticks=n_ticks,
            timestamps=timestamps,
            mids=mids,
            pnl_series=pnl_series,
            inv_series=inv_series,
            fill_counts={aid: len(l.all_fills) for aid, l in ledgers.items()},
            latencies_us={aid: l.latencies_us for aid, l in ledgers.items()},
        )
