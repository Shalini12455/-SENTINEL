"""Adversarial superiority and Hypothesis property-based tests."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from src.agent.market_maker import AdversarialMarketMaker, AgentConfig, NaiveMarketMaker, PlainASMarketMaker
from src.bot_runner import BotAdapter
from src.sim.engine import SimulationEngine
from src.types import Fill, MarketSnapshot


def test_agent_outperforms_naive_under_informed_flow() -> None:
    """Against informed adverse selection, our agent must lose less / earn more than Naive."""
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    seeds = list(range(200, 215))

    for scenario in ("flash_jump", "toxic_burst"):
        naive_pnls = []
        our_pnls = []
        for s in seeds:
            naive = NaiveMarketMaker(agent_id="naive_mm", max_inv=50)
            ours = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", max_inv=50))
            t_naive = engine.run(naive, scenario_name=scenario, seed=s, n_ticks=300, adversary_mode="informed")
            t_ours = engine.run(ours, scenario_name=scenario, seed=s, n_ticks=300, adversary_mode="informed")
            naive_pnls.append(t_naive.pnls[-1])
            our_pnls.append(t_ours.pnls[-1])

        assert float(np.mean(our_pnls)) > float(np.mean(naive_pnls)), (
            f"Expected AdversarialMM mean PnL ({np.mean(our_pnls):.2f}) > Naive ({np.mean(naive_pnls):.2f}) "
            f"on {scenario}"
        )


def test_competing_market_maker_and_spoofer() -> None:
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    ours = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", max_inv=50))
    competitor = AdversarialMarketMaker(AgentConfig(agent_id="comp_mm", max_inv=50))

    trace = engine.run(
        agent=ours,
        scenario_name="thin_liquidity",
        seed=777,
        n_ticks=250,
        competitor=competitor,
        adversary_mode="all",
    )
    assert len(trace.competitor_pnls) == 250
    assert all(abs(q) <= 50 for q in trace.inventories)
    assert all(abs(q) <= 50 for q in trace.competitor_inventories)


def test_shared_book_tournament_and_bot_adapter() -> None:
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    contestants = [
        AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", max_inv=50)),
        PlainASMarketMaker(AgentConfig(agent_id="plain_as", use_toxicity=False, max_inv=50)),
        NaiveMarketMaker(agent_id="naive_mm", max_inv=50),
    ]
    res = engine.run_tournament(contestants, scenario_name="flash_jump", seed=42, n_ticks=200)
    assert set(res.pnl_series.keys()) == {"yubi_mm", "plain_as", "naive_mm"}
    assert all(len(v) == 200 for v in res.pnl_series.values())
    assert all(abs(q) <= 50 for invs in res.inv_series.values() for q in invs)

    adapter = BotAdapter(agent_id="yubi_mm")
    out = adapter.step_json(
        {
            "timestamp": 1,
            "feed_time": 1.0,
            "bids": [[99.98, 20]],
            "asks": [[100.02, 20]],
            "recent_trades": [],
            "last_price": 100.0,
            "mid_price": 100.0,
            "inventory": 0,
            "cash": 0.0,
            "own_fills": [],
        }
    )
    assert out["agent_id"] == "yubi_mm"
    assert out["bid_price"] < out["ask_price"]


def test_noise_market_orders_trade_with_background_depth_not_stp() -> None:
    """Regression test: noise market orders use distinct taker ID and don't cancel background depth."""
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    agent = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", max_inv=50))
    trace = engine.run(agent, scenario_name="calm", seed=42, n_ticks=150, adversary_mode="none")
    noise_vs_noise = [f for f in trace.all_trades if f.maker_id == "noise" and f.taker_id == "noise_taker"]
    assert len(noise_vs_noise) > 0
    # Ensure background replenishment never picks off resting agent quotes.
    assert not any(f.maker_id == "yubi_mm" and f.taker_id == "noise" for f in trace.all_trades)


def test_bot_adapter_bad_input_returns_safe_empty_quote() -> None:
    """Malformed or incomplete JSON payloads must return BAD_INPUT instead of crashing."""
    adapter = BotAdapter(agent_id="yubi_mm")
    for bad in [{}, {"timestamp": "not_an_int"}, {"timestamp": 1, "bids": [["bad", 1]]}, None]:
        resp = adapter.step_json(bad)  # type: ignore[arg-type]
        assert resp["reason"] == "BAD_INPUT"
        assert resp["bid_price"] is None and resp["ask_price"] is None
        assert resp["bid_size"] == 0 and resp["ask_size"] == 0


@given(
    bid_px=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    spread=st.floats(min_value=0.01, max_value=10.0, allow_nan=False, allow_infinity=False),
    bid_sz=st.integers(min_value=1, max_value=500),
    ask_sz=st.integers(min_value=1, max_value=500),
    inventory=st.integers(min_value=-50, max_value=50),
    n_trades=st.integers(min_value=0, max_value=15),
    buy_ratio=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60, deadline=None)
def test_property_quotes_always_satisfy_risk_invariants(
    bid_px: float,
    spread: float,
    bid_sz: int,
    ask_sz: int,
    inventory: int,
    n_trades: int,
    buy_ratio: float,
) -> None:
    max_inv = 50
    tick = 0.01
    agent = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", max_inv=max_inv, tick_size=tick))
    ask_px = bid_px + spread
    n_buys = int(round(n_trades * buy_ratio))
    trades = [
        Fill(
            trade_id=i + 1,
            price=ask_px if i < n_buys else bid_px,
            size=5,
            aggressor_side="BUY" if i < n_buys else "SELL",
            maker_order_id=100 + i,
            taker_order_id=200 + i,
            maker_id="noise",
            taker_id="taker",
            timestamp=1,
        )
        for i in range(n_trades)
    ]
    snap = MarketSnapshot(
        timestamp=1,
        feed_time=1.0,
        bids=[(round(bid_px, 2), bid_sz)],
        asks=[(round(ask_px, 2), ask_sz)],
        recent_trades=trades,
        last_price=0.5 * (bid_px + ask_px),
        mid_price=0.5 * (bid_px + ask_px),
    )
    act = agent.on_tick(snap, inventory=inventory, cash=0.0, own_fills=[])

    assert act.bid_size >= 0 and act.ask_size >= 0
    assert inventory + act.bid_size <= max_inv
    assert inventory - act.ask_size >= -max_inv
    if act.bid_price is not None:
        assert math.isfinite(act.bid_price) and act.bid_price > 0
        assert abs(act.bid_price / tick - round(act.bid_price / tick)) < 1e-8
    if act.ask_price is not None:
        assert math.isfinite(act.ask_price) and act.ask_price > 0
        assert abs(act.ask_price / tick - round(act.ask_price / tick)) < 1e-8
    if act.bid_price is not None and act.ask_price is not None:
        assert act.bid_price < act.ask_price
