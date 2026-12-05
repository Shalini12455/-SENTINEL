# SENTINEL: Adversarial Market-Making Agent

**Live Demo:** https://sentinelmm.streamlit.app

Adaptive market-making agent built around Avellaneda-Stoikov quoting, microprice fair value, EWMA volatility, online order-arrival decay `k`, and an $O(1)$ causal toxicity layer (`OFI + VPIN + post-fill markout`) protected by hard risk invariants.

## 3-Line Quickstart

```bash
pip install -r requirements.lock
make test
make run
```

**Single Docker Command:**

```bash
docker build -t yubi-mm . && docker run --rm yubi-mm
```

*(On Windows without `make`, run `python -m pytest -v` and `python -m src.benchmark --quick --out-dir results/quick`.)*

## Repository Layout

```text
├── Dockerfile / Makefile
├── pyproject.toml / requirements.lock / requirements.txt
├── src/
│   ├── agent/          # estimators.py, toxicity.py, risk.py, market_maker.py
│   ├── sim/            # order_book.py, participants.py, engine.py
│   ├── dashboard/      # 5-page Dark/Light Streamlit UI (app.py)
│   ├── benchmark.py    # 50-seed evaluations, ablation, sensitivity & tournament
│   ├── bot_runner.py   # JSON-lines stdio adapter & tournament CLI
│   └── metrics.py      # PnL, Episode Sharpe (sqrt(252)), drawdown, markout, latency
├── results/            # Committed 50-seed benchmark CSVs (quick runs go to results/quick/)
└── tests/              # 22 tests (order book, invariants, edge cases, adversarial + Hypothesis)
```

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
| `make test` | Runs all `22` `pytest` tests (`order_book`, `invariants`, `edge_cases`, `adversarial`). |
| `make run` | Runs 10-seed sample evaluation writing to `results/quick/` (~15s). |
| `make bench` | Runs full 50-seed evaluation (`250` episodes/agent) and writes `results/*.csv`. |
| `make demo` | Launches the 5-page Dark/Light Streamlit UI (`src/dashboard/app.py`). |
| `make docker` | Builds `yubi-mm:latest` (`python:3.11.9-slim`) and runs `make test` and `make run`. |

## Benchmark Results (50 Held-Out Seeds × 5 Scenarios = 250 Episodes/Agent)

| Agent | Mean PnL | Sharpe (`√252`) | Mean MaxDD | Avg `\|Inv\|` | Fill Ratio | Adverse Cost | p99 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | -79.17 | -0.90 | -120.21 | 23.39 | 0.603 | +0.057 | 27.4 us |
| PlainAS (Tox OFF) | -13.99 | -1.03 | -18.63 | 2.22 | 0.318 | +0.009 | 97.2 us |
| **AdversarialMM (Tox ON)** | **+0.62** | **+0.26** | **-7.97** | **2.16** | **0.145** | **-0.003** | **102.0 us** |

In the 50-round shared-book tournament (`results/tournament_summary.csv`), `AdversarialMM` ranks `#1` (`+0.16` mean PnL vs `-2.19` Conservative, `-11.73` PlainAS, `-65.33` Naive).

## Limitations
- **Near-breakeven aggregate profit (`+0.62`)**: Spread capture barely offsets informed flow; the primary gains are cutting losses and drawdown (`-7.97` vs `-18.63` PlainAS and `-120.21` Naive).
- **Regime losses**: `AdversarialMM` loses in `flash_jump` (`-8.93`) and `high_vol` (`-1.28`) because causal signals react *after* initial toxic flow or 5-tick markouts materialize.
- **Simulation assumptions**: Discrete tick cancel/replace resets queue priority each tick, the `InformedTrader` sees 4 ticks ahead to model private information (never exposed to agents), and the sensitivity grid uses the same held-out seeds (`1000..1009`) with no separate outer validation split.
