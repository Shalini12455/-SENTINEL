"""Shared data contracts for order book, simulator, and market-making agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Side = Literal["BUY", "SELL"]
OrderType = Literal["LIMIT", "MARKET"]


@dataclass(slots=True)
class Order:
    """Represents a single limit or market order in the matching engine."""

    order_id: int
    agent_id: str
    side: Side
    price: float
    size: int
    remaining: int
    timestamp: int
    order_type: OrderType = "LIMIT"


@dataclass(slots=True)
class Fill:
    """Represents an executed trade between a resting maker and incoming taker."""

    trade_id: int
    price: float
    size: int
    aggressor_side: Side
    maker_order_id: int
    taker_order_id: int
    maker_id: str
    taker_id: str
    timestamp: int


@dataclass(slots=True)
class MarketSnapshot:
    """Market data snapshot delivered to quoting agents each tick."""

    timestamp: int
    feed_time: float
    bids: list[tuple[float, int]]
    asks: list[tuple[float, int]]
    recent_trades: list[Fill]
    last_price: float
    mid_price: float | None


@dataclass(slots=True)
class QuoteAction:
    """Two-sided (or one-sided/pulled) quoting instruction returned by an agent."""

    bid_price: float | None
    bid_size: int
    ask_price: float | None
    ask_size: int
    reason: str = "OK"
    diagnostics: dict[str, float] = field(default_factory=dict)
