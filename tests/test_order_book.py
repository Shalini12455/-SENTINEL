"""Tests for price-time priority limit order book matching engine."""

from __future__ import annotations

import pytest

from src.sim.order_book import OrderBook


def test_price_time_priority_and_partial_fills() -> None:
    book = OrderBook(tick_size=0.01)
    oid1, _ = book.submit_limit_order("maker_a", "SELL", 100.05, 5, timestamp=1)
    oid2, _ = book.submit_limit_order("maker_b", "SELL", 100.05, 7, timestamp=2)
    oid3, _ = book.submit_limit_order("maker_c", "SELL", 100.04, 4, timestamp=3)

    # Best price (100.04) fills first, then 100.05 FIFO (maker_a before maker_b).
    fills = book.submit_market_order("taker", "BUY", 10, timestamp=4)
    assert [(f.maker_order_id, f.price, f.size) for f in fills] == [
        (oid3, 100.04, 4),
        (oid1, 100.05, 5),
        (oid2, 100.05, 1),
    ]
    assert book.best_ask() == (100.05, 6)


def test_cancel_and_replace_quotes() -> None:
    book = OrderBook(tick_size=0.01)
    oid, _ = book.submit_limit_order("mm", "BUY", 99.95, 10, timestamp=1)
    assert book.best_bid() == (99.95, 10)
    assert book.cancel_order(oid) is True
    assert book.cancel_order(oid) is False
    assert book.best_bid() is None

    book.replace_agent_quotes("mm", 99.98, 5, 100.02, 5, timestamp=2)
    bids, asks = book.get_l2_snapshot(depth=5)
    assert bids == [(99.98, 5)]
    assert asks == [(100.02, 5)]

    with pytest.raises(ValueError):
        book.replace_agent_quotes("mm", 100.02, 5, 100.02, 5, timestamp=3)


def test_self_trade_prevention() -> None:
    book = OrderBook(tick_size=0.01)
    book.submit_limit_order("mm", "SELL", 100.05, 10, timestamp=1)
    _, fills = book.submit_limit_order("mm", "BUY", 100.06, 5, timestamp=2)
    assert fills == []
    # Resting self ask should be cancelled by STP, leaving only new bid.
    assert book.best_ask() is None
    assert book.best_bid() == (100.06, 5)
