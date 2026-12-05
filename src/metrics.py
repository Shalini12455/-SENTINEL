"""Performance, risk, adverse-selection, and latency metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.sim.engine import SimulationTrace
from src.types import Fill


@dataclass(slots=True)
class EpisodeMetrics:
    """Summary statistics for a single simulation episode."""

    scenario: str
    seed: int
    agent_name: str
    final_pnl: float
    sharpe: float
    max_drawdown: float
    max_abs_inv: int
    avg_abs_inv: float
    fill_count: int
    fill_ratio: float
    mean_markout: float
    adverse_selection_cost: float
    latency_p50_us: float
    latency_p99_us: float


def compute_sharpe(pnls: list[float], annualization: float = 252.0) -> float:
    """Compute Sharpe ratio from per-tick PnL increments."""
    if len(pnls) < 2:
        return 0.0
    arr = np.asarray(pnls, dtype=np.float64)
    diffs = np.diff(arr)
    std = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    if std <= 1e-12:
        return 0.0
    mean = float(np.mean(diffs))
    return float((mean / std) * np.sqrt(annualization))


def compute_max_drawdown(pnls: list[float]) -> float:
    """Compute maximum peak-to-trough drawdown (<= 0.0)."""
    if not pnls:
        return 0.0
    arr = np.asarray(pnls, dtype=np.float64)
    peaks = np.maximum.accumulate(np.maximum(0.0, arr))
    dds = arr - peaks
    return float(np.min(dds))


def compute_fill_markouts(
    fills: list[Fill],
    mids: list[float],
    agent_id: str,
    horizon: int = 5,
) -> list[float]:
    """Compute realized post-fill markout (in price units per unit traded) for all fills."""
    if not fills or not mids:
        return []
    n = len(mids)
    markouts: list[float] = []
    for fill in fills:
        if fill.taker_id == agent_id:
            side = 1.0 if fill.aggressor_side == "BUY" else -1.0
        elif fill.maker_id == agent_id:
            side = 1.0 if fill.aggressor_side == "SELL" else -1.0
        else:
            continue
        idx = min(n - 1, fill.timestamp + horizon)
        mk = side * (mids[idx] - fill.price)
        markouts.append(float(mk))
    return markouts


def compute_episode_metrics(
    trace: SimulationTrace,
    agent_name: str,
    agent_id: str,
    markout_horizon: int = 5,
) -> EpisodeMetrics:
    """Extract all required benchmark metrics from a SimulationTrace."""
    final_pnl = trace.pnls[-1] if trace.pnls else 0.0
    sharpe = compute_sharpe(trace.pnls)
    max_dd = compute_max_drawdown(trace.pnls)
    abs_invs = [abs(q) for q in trace.inventories]
    max_abs_inv = max(abs_invs) if abs_invs else 0
    avg_abs_inv = float(np.mean(abs_invs)) if abs_invs else 0.0

    fill_count = len(trace.fills)
    fill_ratio = float(fill_count) / max(1, trace.quoted_ticks)

    markouts = compute_fill_markouts(trace.fills, trace.mids, agent_id=agent_id, horizon=markout_horizon)
    mean_markout = float(np.mean(markouts)) if markouts else 0.0
    # Adverse-selection cost: positive magnitude of negative average markout (or average adverse component).
    adverse_cost = float(-mean_markout)

    lats = np.asarray(trace.latencies_us, dtype=np.float64) if trace.latencies_us else np.array([0.0])
    p50 = float(np.percentile(lats, 50))
    p99 = float(np.percentile(lats, 99))

    return EpisodeMetrics(
        scenario=trace.scenario,
        seed=trace.seed,
        agent_name=agent_name,
        final_pnl=float(final_pnl),
        sharpe=sharpe,
        max_drawdown=max_dd,
        max_abs_inv=max_abs_inv,
        avg_abs_inv=avg_abs_inv,
        fill_count=fill_count,
        fill_ratio=fill_ratio,
        mean_markout=mean_markout,
        adverse_selection_cost=adverse_cost,
        latency_p50_us=p50,
        latency_p99_us=p99,
    )
