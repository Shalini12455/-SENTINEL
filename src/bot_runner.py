"""Bot integration adapter for external JSON tournament harnesses and local head-to-head rounds."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from src.agent.market_maker import (
    AdversarialMarketMaker,
    AgentConfig,
    NaiveMarketMaker,
    PlainASMarketMaker,
)
from src.metrics import compute_max_drawdown, compute_sharpe
from src.sim.engine import SimulationEngine
from src.types import Fill, MarketSnapshot, QuoteAction


def _parse_fill(raw: dict[str, Any]) -> Fill:
    return Fill(
        trade_id=int(raw.get("trade_id", 0)),
        price=float(raw["price"]),
        size=int(raw["size"]),
        aggressor_side=str(raw["aggressor_side"]),  # type: ignore[arg-type]
        maker_order_id=int(raw.get("maker_order_id", 0)),
        taker_order_id=int(raw.get("taker_order_id", 0)),
        maker_id=str(raw.get("maker_id", "")),
        taker_id=str(raw.get("taker_id", "")),
        timestamp=int(raw.get("timestamp", 0)),
    )


class BotAdapter:
    """JSON/dict adapter around AdversarialMarketMaker for external exchange or tournament harnesses."""

    def __init__(self, agent_id: str = "yubi_mm", cfg: AgentConfig | None = None) -> None:
        resolved_cfg = cfg or AgentConfig(agent_id=agent_id)
        self.agent = AdversarialMarketMaker(resolved_cfg)

    def reset(self) -> None:
        self.agent.reset()

    def step_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Process one incoming JSON market update and return a JSON quote instruction."""
        try:
            if not isinstance(payload, dict):
                raise TypeError("payload must be a JSON object")
            snap = MarketSnapshot(
                timestamp=int(payload["timestamp"]),
                feed_time=float(payload.get("feed_time", payload["timestamp"])),
                bids=[(float(px), int(sz)) for px, sz in payload.get("bids", [])],
                asks=[(float(px), int(sz)) for px, sz in payload.get("asks", [])],
                recent_trades=[_parse_fill(t) for t in payload.get("recent_trades", [])],
                last_price=float(payload.get("last_price", 0.0)),
                mid_price=float(payload["mid_price"]) if payload.get("mid_price") is not None else None,
            )
            own_fills = [_parse_fill(f) for f in payload.get("own_fills", [])]
            inventory = int(payload.get("inventory", 0))
            cash = float(payload.get("cash", 0.0))
        except (KeyError, TypeError, ValueError):
            return {
                "agent_id": self.agent.agent_id,
                "bid_price": None,
                "bid_size": 0,
                "ask_price": None,
                "ask_size": 0,
                "reason": "BAD_INPUT",
            }

        action: QuoteAction = self.agent.on_tick(
            snapshot=snap,
            inventory=inventory,
            cash=cash,
            own_fills=own_fills,
        )
        return {
            "agent_id": self.agent.agent_id,
            "bid_price": action.bid_price,
            "bid_size": action.bid_size,
            "ask_price": action.ask_price,
            "ask_size": action.ask_size,
            "reason": action.reason,
        }


def run_stdio_loop(agent_id: str = "yubi_mm") -> None:
    """Read newline-delimited JSON ticks from stdin and emit quote JSON on stdout."""
    adapter = BotAdapter(agent_id=agent_id)
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            resp = {
                "agent_id": adapter.agent.agent_id,
                "bid_price": None,
                "bid_size": 0,
                "ask_price": None,
                "ask_size": 0,
                "reason": "BAD_INPUT",
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        if isinstance(payload, dict) and payload.get("cmd") == "reset":
            adapter.reset()
            sys.stdout.write(json.dumps({"status": "reset"}) + "\n")
            sys.stdout.flush()
            continue
        resp = adapter.step_json(payload)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


def run_head_to_head(scenario: str = "flash_jump", seed: int = 42, n_ticks: int = 350) -> None:
    """Run all bots head-to-head on the same shared order book and print leaderboard."""
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    contestants = [
        AdversarialMarketMaker(AgentConfig(agent_id="You (AdversarialMM)")),
        PlainASMarketMaker(AgentConfig(agent_id="Competitor A (PlainAS)", use_toxicity=False)),
        AdversarialMarketMaker(AgentConfig(agent_id="Competitor B (Conservative)", gamma_base=16.0, spread_tox_mult=1.2)),
        NaiveMarketMaker(agent_id="Naive MM"),
    ]
    res = engine.run_tournament(contestants, scenario_name=scenario, seed=seed, n_ticks=n_ticks)
    rows = []
    for ag in contestants:
        aid = ag.agent_id
        pnls = res.pnl_series[aid]
        rows.append(
            (
                aid,
                pnls[-1],
                compute_sharpe(pnls),
                compute_max_drawdown(pnls),
                res.inv_series[aid][-1],
                res.fill_counts[aid],
            )
        )
    rows.sort(key=lambda r: r[1], reverse=True)
    print(f"\n=== HEAD-TO-HEAD SHARED-BOOK TOURNAMENT ({scenario}, seed={seed}) ===")
    print(f"{'#':<3} {'Bot':<28} {'PnL':>10} {'Sharpe':>8} {'MaxDD':>9} {'Inv':>6} {'Fills':>6}")
    for rank, (aid, pnl, sh, dd, inv, fills) in enumerate(rows, start=1):
        print(f"{rank:<3} {aid:<28} {pnl:>10.2f} {sh:>8.2f} {dd:>9.2f} {inv:>6d} {fills:>6d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi MM Bot Runner (stdio adapter or shared-book tournament).")
    parser.add_argument("--stdio", action="store_true", help="Run JSON-lines stdin/stdout bot loop.")
    parser.add_argument("--tournament", action="store_true", help="Run local head-to-head shared-book tournament.")
    parser.add_argument("--scenario", type=str, default="flash_jump", help="Scenario for local tournament.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for local tournament.")
    parser.add_argument("--ticks", type=int, default=350, help="Ticks for local tournament.")
    args = parser.parse_args()

    if args.stdio:
        run_stdio_loop()
    else:
        run_head_to_head(scenario=args.scenario, seed=args.seed, n_ticks=args.ticks)


if __name__ == "__main__":
    main()
