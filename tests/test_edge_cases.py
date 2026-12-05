"""Edge-case tests: empty book, one-sided book, zero vol, crossed market, 10x gap, stale feed, NaN."""

from __future__ import annotations

import math

from src.agent.market_maker import AdversarialMarketMaker, AgentConfig
from src.types import MarketSnapshot


def _assert_valid_action(act) -> None:
    assert act.bid_size >= 0
    assert act.ask_size >= 0
    if act.bid_price is not None:
        assert math.isfinite(act.bid_price) and act.bid_price > 0
    if act.ask_price is not None:
        assert math.isfinite(act.ask_price) and act.ask_price > 0
    if act.bid_price is not None and act.ask_price is not None:
        assert act.bid_price < act.ask_price


def test_empty_and_one_sided_books() -> None:
    agent = AdversarialMarketMaker(AgentConfig())
    # Empty book
    act_empty = agent.on_tick(
        MarketSnapshot(0, 0.0, [], [], [], last_price=100.0, mid_price=None),
        inventory=0,
        cash=0.0,
        own_fills=[],
    )
    _assert_valid_action(act_empty)
    assert act_empty.bid_price is not None and act_empty.ask_price is not None

    # Bid-only book
    act_bid_only = agent.on_tick(
        MarketSnapshot(1, 1.0, [(99.90, 15)], [], [], last_price=99.90, mid_price=None),
        inventory=0,
        cash=0.0,
        own_fills=[],
    )
    _assert_valid_action(act_bid_only)

    # Ask-only book
    act_ask_only = agent.on_tick(
        MarketSnapshot(2, 2.0, [], [(100.10, 15)], [], last_price=100.10, mid_price=None),
        inventory=0,
        cash=0.0,
        own_fills=[],
    )
    _assert_valid_action(act_ask_only)


def test_zero_volatility_does_not_collapse_spread() -> None:
    agent = AdversarialMarketMaker(AgentConfig())
    for t in range(80):
        snap = MarketSnapshot(
            timestamp=t,
            feed_time=float(t),
            bids=[(99.98, 20)],
            asks=[(100.02, 20)],
            recent_trades=[],
            last_price=100.0,
            mid_price=100.0,
        )
        act = agent.on_tick(snap, inventory=0, cash=0.0, own_fills=[])
        _assert_valid_action(act)
        assert act.bid_price is not None and act.ask_price is not None
        assert (act.ask_price - act.bid_price) >= agent.cfg.tick_size


def test_crossed_and_locked_market() -> None:
    agent = AdversarialMarketMaker(AgentConfig())
    for b_px, a_px in [(100.05, 100.00), (100.00, 100.00)]:
        snap = MarketSnapshot(
            timestamp=1,
            feed_time=1.0,
            bids=[(b_px, 10)],
            asks=[(a_px, 10)],
            recent_trades=[],
            last_price=100.0,
            mid_price=0.5 * (b_px + a_px),
        )
        act = agent.on_tick(snap, inventory=0, cash=0.0, own_fills=[])
        _assert_valid_action(act)


def test_ten_x_price_gap() -> None:
    agent = AdversarialMarketMaker(AgentConfig())
    # Establish baseline at 100.0
    for t in range(5):
        snap = MarketSnapshot(t, float(t), [(99.98, 20)], [(100.02, 20)], [], 100.0, 100.0)
        _assert_valid_action(agent.on_tick(snap, 0, 0.0, []))

    # Sudden 10x price jump to 1000.0
    snap_10x = MarketSnapshot(5, 5.0, [(999.80, 20)], [(1000.20, 20)], [], 1000.0, 1000.0)
    act = agent.on_tick(snap_10x, inventory=0, cash=0.0, own_fills=[])
    _assert_valid_action(act)
    assert act.bid_price is not None and act.ask_price is not None
    assert 950.0 < act.bid_price < act.ask_price < 1050.0


def test_stale_feed_kill_switch_and_recovery() -> None:
    agent = AdversarialMarketMaker(AgentConfig(max_stale_ticks=3, max_feed_lag=2.0))
    # Normal tick
    act0 = agent.on_tick(
        MarketSnapshot(0, 0.0, [(99.98, 20)], [(100.02, 20)], [], 100.0, 100.0),
        inventory=0,
        cash=0.0,
        own_fills=[],
    )
    assert act0.reason == "OK"

    # Stale feed (feed_time lags behind timestamp by > 2.0)
    act_stale = agent.on_tick(
        MarketSnapshot(5, 1.0, [(99.98, 20)], [(100.02, 20)], [], 100.0, 100.0),
        inventory=0,
        cash=0.0,
        own_fills=[],
    )
    assert act_stale.reason == "KILL_STALE_FEED"
    assert act_stale.bid_price is None and act_stale.ask_price is None
    assert act_stale.bid_size == 0 and act_stale.ask_size == 0

    # Feed restored
    act_rec = agent.on_tick(
        MarketSnapshot(6, 6.0, [(99.98, 20)], [(100.02, 20)], [], 100.0, 100.0),
        inventory=0,
        cash=0.0,
        own_fills=[],
    )
    assert act_rec.reason == "OK"
    _assert_valid_action(act_rec)


def test_nan_and_inf_inputs_never_reach_orders() -> None:
    agent = AdversarialMarketMaker(AgentConfig())
    # Warm up valid fair
    agent.on_tick(
        MarketSnapshot(0, 0.0, [(99.98, 20)], [(100.02, 20)], [], 100.0, 100.0),
        inventory=0,
        cash=0.0,
        own_fills=[],
    )
    # Inject NaN / Inf values
    bad_snap = MarketSnapshot(
        timestamp=1,
        feed_time=1.0,
        bids=[(float("nan"), 10), (99.90, 5)],
        asks=[(float("inf"), 10)],
        recent_trades=[],
        last_price=float("nan"),
        mid_price=float("nan"),
    )
    act = agent.on_tick(bad_snap, inventory=0, cash=0.0, own_fills=[])
    _assert_valid_action(act)
