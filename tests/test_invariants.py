"""Empirical proof of the 6 core invariants across seeds and scenarios."""

from __future__ import annotations

import math

import pytest

from src.agent.market_maker import AdversarialMarketMaker, AgentConfig
from src.sim.engine import SCENARIOS, SimulationEngine
from src.types import MarketSnapshot


@pytest.mark.parametrize("scenario", list(SCENARIOS.keys()))
def test_invariants_across_seeds_and_scenarios(scenario: str) -> None:
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    max_inv = 40
    tick = 0.01

    for seed in (11, 23, 37, 42, 79, 105):
        agent = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", max_inv=max_inv, tick_size=tick))
        trace = engine.run(agent=agent, scenario_name=scenario, seed=seed, n_ticks=220, record_depth_every=0)

        # 1. Inventory never exceeds the limit.
        assert all(abs(q) <= max_inv for q in trace.inventories)

        # 2. Bid < ask on every two-sided quote, always.
        # 3. No negative sizes, prices strictly on the tick grid.
        for b_px, a_px, b_sz, a_sz in zip(trace.bid_prices, trace.ask_prices, trace.bid_sizes, trace.ask_sizes):
            assert b_sz >= 0 and a_sz >= 0
            if b_px is not None:
                assert math.isfinite(b_px) and b_px > 0
                assert abs(b_px / tick - round(b_px / tick)) < 1e-8
            if a_px is not None:
                assert math.isfinite(a_px) and a_px > 0
                assert abs(a_px / tick - round(a_px / tick)) < 1e-8
            if b_px is not None and a_px is not None:
                assert b_px < a_px

        # 3b. No self-trades anywhere in the episode.
        for fl in trace.all_trades:
            assert fl.maker_id != fl.taker_id

        # 5. Exact PnL accounting identity: cash + inventory * mark == reported PnL.
        for cash, inv, mark, pnl in zip(trace.cashes, trace.inventories, trace.mids, trace.pnls):
            assert abs((cash + inv * mark) - pnl) < 1e-9


def test_determinism_identical_seeds() -> None:
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    a1 = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm"))
    a2 = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm"))

    t1 = engine.run(a1, scenario_name="flash_jump", seed=1234, n_ticks=250)
    t2 = engine.run(a2, scenario_name="flash_jump", seed=1234, n_ticks=250)

    assert t1.pnls == t2.pnls
    assert t1.inventories == t2.inventories
    assert t1.bid_prices == t2.bid_prices
    assert t1.ask_prices == t2.ask_prices
    assert [(f.price, f.size, f.aggressor_side) for f in t1.fills] == [
        (f.price, f.size, f.aggressor_side) for f in t2.fills
    ]


def test_spread_widens_monotonically_with_toxicity() -> None:
    agent = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm"))
    tox_levels = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]
    spreads = [agent.compute_reaction(base_spread=0.04, toxicity=tx, toxic_side="NONE")[0] for tx in tox_levels]
    assert all(spreads[i] < spreads[i + 1] for i in range(len(spreads) - 1))

    # Also verify end-to-end on_tick quote spread is non-decreasing as toxic flow increases.
    snap_calm = MarketSnapshot(
        timestamp=1,
        feed_time=1.0,
        bids=[(99.98, 20)],
        asks=[(100.02, 20)],
        recent_trades=[],
        last_price=100.0,
        mid_price=100.0,
    )
    a_low = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm"))
    q_low = a_low.on_tick(snap_calm, inventory=0, cash=0.0, own_fills=[])

    from src.types import Fill

    toxic_trades = [
        Fill(i, 100.02, 20, "BUY", 100 + i, 200 + i, "noise", "informed", 1)
        for i in range(1, 15)
    ]
    snap_toxic = MarketSnapshot(
        timestamp=1,
        feed_time=1.0,
        bids=[(99.98, 20)],
        asks=[(100.02, 20)],
        recent_trades=toxic_trades,
        last_price=100.02,
        mid_price=100.0,
    )
    a_high = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", hard_tox_threshold=1.1))
    q_high = a_high.on_tick(snap_toxic, inventory=0, cash=0.0, own_fills=[])

    assert q_low.bid_price is not None and q_low.ask_price is not None
    assert q_high.bid_price is not None and q_high.ask_price is not None
    assert (q_high.ask_price - q_high.bid_price) > (q_low.ask_price - q_low.bid_price)
