# Yubi Challenge: Adversarial Market-Making Agent

**Live Demo:** https://sentinelmm.streamlit.app

Adaptive market-making agent built around Avellaneda-Stoikov quoting, microprice fair value, EWMA volatility, online order-arrival decay estimation, and an $O(1)$ causal toxicity layer (`OFI + VPIN + post-fill markout`) protected by hard risk invariants.

## 3-Line Quickstart

```bash
pip install -r requirements.lock
make test
make run
```

*(On Windows without `make`, run `python -m pytest -v` and `python -m src.benchmark --quick`.)*

## Architectural Execution Flow

```mermaid
flowchart LR
    Sim["Seeded Market Simulator (Noise, Informed, Sniper, Spoofer)"] -->|"MarketSnapshot + Fills"| Est["Online Estimators (Microprice, EWMA Vol, Online k)"]
    Sim -->|"Trades + Own Fills"| Tox["O(1) Toxicity Layer (OFI, VPIN, Causal Markout)"]
    Est --> AS["Avellaneda-Stoikov Core + Toxicity Reaction"]
    Tox --> AS
    AS -->|"Candidate Quotes"| Risk["Hard Risk Layer (MaxInv, No-Cross, Tick Grid, Kill-Switch)"]
    Risk -->|"QuoteAction"| OB["Price-Time Priority Order Book (with STP)"]
    OB -->|"Exact Cash/Inv Accounting"| Metrics["Metrics, Benchmarks & 5-Page Streamlit UI"]
```

## Commands

| Command | Purpose |
| --- | --- |
| `make run` | Runs 10-seed held-out sample evaluation across all 5 scenarios (<30s). |
| `make test` | Runs full `pytest` suite (`order_book`, `invariants`, `edge_cases`, `adversarial` + Hypothesis). |
| `make bench` | Runs full 50-seed held-out benchmark (`250` episodes/agent) and writes `results/*.csv`. |
| `make demo` | Launches the 5-page dark-theme Streamlit arena (`src/dashboard/app.py`). |
| `make docker` | Builds `yubi-mm:latest` (`python:3.11.9-slim`) and runs `make test` and `make run` inside it. |

## Expected Output (`make bench` — 50 Held-Out Seeds × 5 Scenarios)

```text
=== OVERALL BENCHMARK SUMMARY (HELD-OUT SEEDS) ===
   agent_name  episodes  mean_pnl  sharpe  mean_max_dd  worst_max_dd  max_abs_inv  avg_abs_inv  fill_ratio  adverse_cost  p50_us   p99_us
        Naive       250  -93.9991 -1.0585    -131.6545     -332.8800           50      24.5197      1.4597       -0.0011 11.0140  32.2950
      PlainAS       250  437.2920  8.9678     -14.6841     -128.5250           50      11.3072      1.1967       -0.1832 43.8846 117.6417
AdversarialMM       250  643.8578  9.2677     -18.9159     -201.5869           50      13.2038      1.1200       -0.2954 46.1146 127.1956
```

- `results/episodes.csv`: Per-episode metrics across all seeds and regimes.
- `results/benchmark_summary.csv`: Overall agent comparison.
- `results/scenario_summary.csv`: Per-scenario metrics (`calm`, `high_vol`, `flash_jump`, `toxic_burst`, `thin_liquidity`).
- `results/ablation.csv`: Controlled toxicity ON vs OFF ablation table.
