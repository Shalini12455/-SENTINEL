# Problem 3: Adversarial Market-Making Agent

Submission Header: 3. Adversarial Market-Making Agent  
Candidate Name: Badveli Shalini Reddy  
Institution & Roll Identifier: VIT - 23BCE20307  
GitHub Repository Link: https://github.com/Shalini12455/-SENTINEL.git  
Target Commit Hash: `7a0549d1fc1bf308421999b5144589779b843e5d`  
Live Demo: https://sentinelmm.streamlit.app

## 1. Problem Definition
Market makers earn the bid-ask spread from uninformed noise flow while facing adverse selection from informed traders, momentum snipers, and spoofers who exploit stale quotes ahead of price moves. Naive fixed-spread quoting accumulates toxic inventory and loses heavily (`-79.17` mean PnL across 250 held-out episodes). The objective is a deterministic, low-latency Python bot that adapts online without regime lookup tables and strictly obeys inventory, quote-integrity, and kill-switch invariants.

## 2. Solution Approach
From a user's view, a market update enters either via `SimulationEngine` or JSON lines in `BotAdapter` (`src/bot_runner.py`), flows through `MarketSnapshot -> online estimators -> Avellaneda-Stoikov quoting -> toxicity reaction -> hard risk checks`, and emits a tick-aligned `QuoteAction` (`bid_price`, `bid_size`, `ask_price`, `ask_size`, `reason`).

The core trade-off is fill capture versus adverse-selection defense: widening spreads and pulling toxic-side quotes cuts fill ratio from `0.318` (PlainAS) to `0.145`, sacrificing small spread profits in `calm` (`+3.25` vs `+4.15`) to avoid large informed losses in volatile and toxic regimes.

## 3. User Interface
A 5-page Dark/Light Streamlit dashboard (`make demo`): **Live Arena** (tick playback, sparklines, L2 depth, equity/drawdown), **Risk & Inventory** (`+/-50` bands, kill-switch log), **Adversary Lab** (isolated adversaries, markouts), **Benchmarks** (ablation, sensitivity, latency), and **Leaderboard** (shared-book tournament).

## 4. System Architecture
- **Fair Value (`src/agent/estimators.py`)**: Top-of-book microprice `(bid_px*ask_sz + ask_px*bid_sz)/(bid_sz + ask_sz)` leans away from thin liquidity with fallbacks for empty, one-sided, and crossed books.
- **Volatility & Online `k`**: EWMA of mid-price log returns (`lambda=0.94`) adapts online; arrival decay `k` updates from own fill rates (`k_alpha=0.08`) while `gamma` scales with realized volatility.
- **Avellaneda-Stoikov Core (`src/agent/market_maker.py`)**: Dimensionless relative formulation with receding horizon `tau=5.0` prevents end-of-episode spread collapse and handles 10x price gaps.
- **Toxicity Layer (`src/agent/toxicity.py`)**: Blends incremental $O(1)$ OFI (`w=0.45`), dynamic-bucket VPIN (`w=0.30`), and causal 5-tick post-fill markout (`w=0.25`, bounded `deque(maxlen=1000)`).

## 5. Invariants and Edge Conditions
`src/agent/risk.py` enforces hard overrides verified across seeds and Hypothesis fuzzing (`tests/`):
1. `|inventory| <= 50` (quotes reducing side only at cap and clamps order sizes).
2. `bid < ask` on every two-sided quote after `0.01` tick rounding.
3. Zero self-trades (`OrderBook` STP + distinct `noise_taker` ID), non-negative sizes, tick-grid prices.
4. Byte-identical determinism per `PCG64` seed.
5. Exact accounting identity: `cash + inventory * mark == reported_pnl` within `1e-9`.
6. Monotonic spread widening with toxicity.

Edge cases tested: empty/one-sided/crossed books, zero volatility, 10x price gap, stale-feed kill switch and recovery, `NaN`/`Inf` fallbacks, and malformed JSON `BAD_INPUT` handling.

## 6. Benchmarks
Evaluated on 50 held-out seeds (`1000..1049`, `350` ticks/episode, `250` episodes/agent). Params: `max_inv=50`, `gamma_base=8.0`, `tau=5.0`, `ofi_window=40`, `vpin_buckets=12`, `markout_horizon=5`, `hard_tox_threshold=0.58`.

| Agent | Mean PnL | Sharpe (`√252`) | Mean MaxDD | Avg \|Inv\| | Fill Ratio | Adverse Cost | p99 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | -79.17 | -0.90 | -120.21 | 23.39 | 0.603 | +0.057 | 27.4 us |
| PlainAS (Tox OFF) | -13.99 | -1.03 | -18.63 | 2.22 | 0.318 | +0.009 | 97.2 us |
| **AdversarialMM (Tox ON)** | **+0.62** | **+0.26** | **-7.97** | **2.16** | **0.145** | **-0.003** | **102.0 us** |

Toxicity ON helps in 4/5 scenarios (`high_vol` `-35.10 -> -1.28`, `toxic_burst` `-15.51 -> +4.58`, `flash_jump` `-21.84 -> -8.93`, `thin_liquidity` `-1.65 -> +5.45`; `calm` `+4.15 -> +3.25`). Overall profit is near breakeven (`+0.62`), and it ranks `#1` (`+0.16`) in the 50-round shared-book tournament.

## 7. Trade-offs and Scalability
Single-threaded Python averages `~41 us` median (`~102 us` p99) per tick. At 10x rate or concurrent multi-instrument streams, bottlenecks are per-tick L2 snapshot copying, Python `Fill`/`Order` object allocation, and sequential agent calls in `run_tournament`; moving matching and rolling windows to Rust/Cython ring buffers and dispatching independent instruments across worker threads/processes (`BotAdapter`) removes GIL contention.

## 8. AI Assistance Audit Log
**Tools used:** Antigravity AI coding assistant (Google Gemini) for scaffolding, simulator/agent implementation, tests, and Streamlit UI.  
**Real bug caught:** In the initial simulator, `NoiseTrader` used `"noise"` for both passive background orders and market orders, causing `OrderBook` self-trade prevention to cancel background depth and inflate `AdversarialMM` PnL to `+643.86`. Giving market orders `"noise_taker"` and cancelling stale agent quotes before depth rebuild fixed it (`+0.62` realistic PnL), verified by `test_noise_market_orders_trade_with_background_depth_not_stp`.
