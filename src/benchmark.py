"""Benchmark and ablation runner across held-out seeds and adversarial scenarios."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.agent.market_maker import (
    AdversarialMarketMaker,
    AgentConfig,
    NaiveMarketMaker,
    PlainASMarketMaker,
)
from src.metrics import EpisodeMetrics, compute_episode_metrics, compute_max_drawdown, compute_sharpe
from src.sim.engine import SCENARIOS, SimulationEngine


def make_agent(name: str):
    """Instantiate one of the benchmarked market-making agents."""
    if name == "Naive":
        return NaiveMarketMaker(agent_id="naive_mm", max_inv=50)
    if name == "PlainAS":
        return PlainASMarketMaker(AgentConfig(agent_id="plain_as", use_toxicity=False, max_inv=50))
    if name == "AdversarialMM":
        return AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", use_toxicity=True, max_inv=50))
    raise ValueError(f"Unknown agent name: {name}")


def run_benchmark(
    n_seeds: int = 50,
    seed_start: int = 1000,
    n_ticks: int = 350,
    out_dir: str | Path = "results",
    scenarios: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all agents across held-out seeds and scenarios, saving CSV reports."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    scenario_list = scenarios or list(SCENARIOS.keys())
    agent_names = ["Naive", "PlainAS", "AdversarialMM"]

    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    rows: list[dict] = []

    for sc in scenario_list:
        for offset in range(n_seeds):
            seed = seed_start + offset
            for aname in agent_names:
                agent = make_agent(aname)
                trace = engine.run(
                    agent=agent,
                    scenario_name=sc,
                    seed=seed,
                    n_ticks=n_ticks,
                    record_depth_every=0,
                )
                ep: EpisodeMetrics = compute_episode_metrics(
                    trace=trace,
                    agent_name=aname,
                    agent_id=agent.agent_id,
                    markout_horizon=5,
                )
                rows.append(asdict(ep))

    episodes_df = pd.DataFrame(rows)
    episodes_df.to_csv(out_path / "episodes.csv", index=False)

    summary_df = (
        episodes_df.groupby("agent_name", sort=False)
        .agg(
            episodes=("seed", "count"),
            mean_pnl=("final_pnl", "mean"),
            sharpe=("sharpe", "mean"),
            mean_max_dd=("max_drawdown", "mean"),
            worst_max_dd=("max_drawdown", "min"),
            max_abs_inv=("max_abs_inv", "max"),
            avg_abs_inv=("avg_abs_inv", "mean"),
            fill_ratio=("fill_ratio", "mean"),
            adverse_cost=("adverse_selection_cost", "mean"),
            p50_us=("latency_p50_us", "mean"),
            p99_us=("latency_p99_us", "mean"),
        )
        .reset_index()
    )
    summary_df.to_csv(out_path / "benchmark_summary.csv", index=False)

    scenario_df = (
        episodes_df.groupby(["scenario", "agent_name"], sort=False)
        .agg(
            mean_pnl=("final_pnl", "mean"),
            sharpe=("sharpe", "mean"),
            mean_max_dd=("max_drawdown", "mean"),
            avg_abs_inv=("avg_abs_inv", "mean"),
            fill_ratio=("fill_ratio", "mean"),
            adverse_cost=("adverse_selection_cost", "mean"),
            p99_us=("latency_p99_us", "mean"),
        )
        .reset_index()
    )
    scenario_df.to_csv(out_path / "scenario_summary.csv", index=False)

    # Ablation table: Toxicity OFF (PlainAS) vs Toxicity ON (AdversarialMM)
    off_df = scenario_df[scenario_df["agent_name"] == "PlainAS"].set_index("scenario")
    on_df = scenario_df[scenario_df["agent_name"] == "AdversarialMM"].set_index("scenario")
    ablation_rows = []
    for sc in scenario_list:
        ablation_rows.append(
            {
                "scenario": sc,
                "pnl_tox_off": float(off_df.loc[sc, "mean_pnl"]),
                "pnl_tox_on": float(on_df.loc[sc, "mean_pnl"]),
                "delta_pnl": float(on_df.loc[sc, "mean_pnl"] - off_df.loc[sc, "mean_pnl"]),
                "sharpe_tox_off": float(off_df.loc[sc, "sharpe"]),
                "sharpe_tox_on": float(on_df.loc[sc, "sharpe"]),
                "adverse_cost_off": float(off_df.loc[sc, "adverse_cost"]),
                "adverse_cost_on": float(on_df.loc[sc, "adverse_cost"]),
                "max_dd_off": float(off_df.loc[sc, "mean_max_dd"]),
                "max_dd_on": float(on_df.loc[sc, "mean_max_dd"]),
            }
        )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_path / "ablation.csv", index=False)

    return episodes_df, summary_df, scenario_df, ablation_df


def run_sensitivity_and_tournament(
    n_seeds: int = 10,
    seed_start: int = 1000,
    n_ticks: int = 350,
    out_dir: str | Path = "results",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run parameter sensitivity grid and multi-seed head-to-head shared-book tournament."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)

    # 1. Parameter sensitivity across (gamma_base, spread_tox_mult) on held-out seeds
    sens_rows: list[dict] = []
    for gamma_base in (4.0, 8.0, 12.0, 16.0):
        for tox_mult in (1.2, 1.8, 2.4, 3.0):
            pnls = []
            sharpes = []
            for sc in SCENARIOS:
                for offset in range(n_seeds):
                    seed = seed_start + offset
                    ag = AdversarialMarketMaker(
                        AgentConfig(agent_id="yubi_mm", gamma_base=gamma_base, spread_tox_mult=tox_mult)
                    )
                    tr = engine.run(ag, scenario_name=sc, seed=seed, n_ticks=n_ticks, record_depth_every=0)
                    pnls.append(tr.pnls[-1])
                    sharpes.append(compute_sharpe(tr.pnls))
            sens_rows.append(
                {
                    "gamma_base": gamma_base,
                    "spread_tox_mult": tox_mult,
                    "mean_pnl": float(sum(pnls) / len(pnls)),
                    "mean_sharpe": float(sum(sharpes) / len(sharpes)),
                }
            )
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out_path / "sensitivity.csv", index=False)

    # 2. Multi-seed shared-book head-to-head tournament across all 5 scenarios
    t_rows: list[dict] = []
    for sc in SCENARIOS:
        for offset in range(n_seeds):
            seed = seed_start + offset
            contestants = [
                AdversarialMarketMaker(AgentConfig(agent_id="You (AdversarialMM)")),
                PlainASMarketMaker(AgentConfig(agent_id="Competitor A (PlainAS)", use_toxicity=False)),
                AdversarialMarketMaker(
                    AgentConfig(agent_id="Competitor B (Conservative)", gamma_base=16.0, spread_tox_mult=1.2)
                ),
                NaiveMarketMaker(agent_id="Naive MM"),
            ]
            res = engine.run_tournament(contestants, scenario_name=sc, seed=seed, n_ticks=n_ticks)
            for ag in contestants:
                aid = ag.agent_id
                pnls = res.pnl_series[aid]
                t_rows.append(
                    {
                        "scenario": sc,
                        "seed": seed,
                        "Agent": aid,
                        "pnl": float(pnls[-1]),
                        "sharpe": compute_sharpe(pnls),
                        "max_dd": compute_max_drawdown(pnls),
                        "fills": int(res.fill_counts[aid]),
                    }
                )
    t_raw = pd.DataFrame(t_rows)
    t_summary = (
        t_raw.groupby("Agent", sort=False)
        .agg(
            rounds=("seed", "count"),
            mean_pnl=("pnl", "mean"),
            sharpe=("sharpe", "mean"),
            mean_max_dd=("max_dd", "mean"),
            avg_fills=("fills", "mean"),
        )
        .sort_values("mean_pnl", ascending=False)
        .reset_index()
    )
    t_summary.insert(0, "#", range(1, len(t_summary) + 1))
    t_summary.to_csv(out_path / "tournament_summary.csv", index=False)
    return sens_df, t_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Yubi adversarial market-making benchmarks.")
    parser.add_argument("--seeds", type=int, default=50, help="Number of held-out seeds per scenario.")
    parser.add_argument("--seed-start", type=int, default=1000, help="Starting held-out seed.")
    parser.add_argument("--ticks", type=int, default=350, help="Ticks per episode.")
    parser.add_argument("--out-dir", type=str, default="results", help="Output CSV directory.")
    parser.add_argument("--quick", action="store_true", help="Fast sample evaluation (10 seeds).")
    args = parser.parse_args()

    n_seeds = 10 if args.quick else args.seeds
    _, summary_df, scenario_df, ablation_df = run_benchmark(
        n_seeds=n_seeds,
        seed_start=args.seed_start,
        n_ticks=args.ticks,
        out_dir=args.out_dir,
    )
    sens_df, tourn_df = run_sensitivity_and_tournament(
        n_seeds=3 if args.quick else min(10, n_seeds),
        seed_start=args.seed_start,
        n_ticks=args.ticks,
        out_dir=args.out_dir,
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print("\n=== OVERALL BENCHMARK SUMMARY (HELD-OUT SEEDS) ===")
    print(summary_df.round(4).to_string(index=False))
    print("\n=== SCENARIO BREAKDOWN ===")
    print(scenario_df.round(4).to_string(index=False))
    print("\n=== ABLATION: TOXICITY LAYER OFF vs ON ===")
    print(ablation_df.round(4).to_string(index=False))
    print("\n=== PARAMETER SENSITIVITY (HELD-OUT SEEDS) ===")
    print(sens_df.round(4).to_string(index=False))
    print("\n=== MULTI-SEED SHARED-BOOK TOURNAMENT ===")
    print(tourn_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
