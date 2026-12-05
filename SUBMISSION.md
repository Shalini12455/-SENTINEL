# Problem 3: Adversarial Market-Making Agent
Submission Header: 3.Adversarial Market-Making Agent
Candidate Name:Badveli Shalini reddy
Institution & Roll Identifier:VIT - 23BCE20307
GitHub Repository Link:https://github.com/Shalini12455/-SENTINEL.git
Target Commit Hash: 8b6e04e382a2dfeb2c933e16b06c2cb900bc8076
**Candidate:** Shalini | **Repository:** https://github.com/Shalini12455/-SENTINEL | **Core Commit:** `8b6e04e`

## 1. Problem Definition
Market makers earn the bid-ask spread from uninformed noise flow while facing adverse selection from informed traders, momentum snipers, and spoofers who exploit stale quotes around price jumps. Naive fixed-spread quoting accumulates toxic inventory right before adverse moves, yielding negative PnL (`-94.00` mean across 250 held-out episodes). The goal is a deterministic, low-latency Python agent that quotes profitably across calm, high-volatility, flash-jump, toxic-burst, and thin-liquidity regimes while strictly obeying inventory, quote-integrity, and kill-switch invariants.

## 2. Solution Approach
Each tick flows through a causal pipeline: `MarketSnapshot -> microprice fair value + EWMA volatility + online arrival decay k -> Avellaneda-Stoikov reservation price & half-spread -> toxicity reaction (spread widening, directional skew, size throttling, toxic-side cooldown pull) -> hard risk guardrails -> limit order book`.

The central trade-off is spread capture versus adverse-selection protection: widening spreads and pulling toxic-side quotes reduces fill ratio (`1.20` to `1.12` fills/quoted-side-tick) but cuts toxic fills, lifting mean markout from `+0.183` to `+0.295` and raising mean PnL from `+437.29` to `+643.86`.

## 3. User Interface
A 5-page dark-theme Streamlit app (`make demo`): (1) **Live Arena** with price/quotes/fills, L2 book ladder, and equity/drawdown playback; (2) **Risk & Inventory** with `+/-50` bands and kill-switch log; (3) **Adversary Lab** with toxicity-vs-spread and markout distributions; (4) **Benchmarks** with scenario bars and toxicity ablation; (5) **Leaderboard**.

## 4. System Architecture
- **Fair Value (`src/agent/estimators.py`)**: Top-of-book microprice `(bid_px*ask_sz + ask_px*bid_sz)/(bid_sz + ask_sz)` leans away from thin liquidity and provides a fast, parameter-free directional edge, with clean fallbacks for one-sided/empty/crossed books.
- **Volatility & Online `k`**: EWMA of mid-price log returns (`lambda=0.94`) adapts online without regime tables. Order-arrival decay `k` updates online from observed fill rates (`k_alpha=0.08`), while risk aversion `gamma` scales with realized volatility.
- **Avellaneda-Stoikov Core (`src/agent/market_maker.py`)**: Dimensionless, price-scale-invariant formulation with a stationary receding horizon (`tau=5.0`) prevents end-of-episode spread collapse and handles 10x price gaps.
- **Toxicity Layer (`src/agent/toxicity.py`)**: Blends incremental $O(1)$ OFI (`w=0.45`), dynamic-bucket VPIN (`w=0.30`), and strictly causal 5-tick post-fill markout (`w=0.25`) into `toxicity in [0, 1]`.

## 5. Invariants and Edge Conditions
`src/agent/risk.py` enforces hard overrides verified by `tests/test_invariants.py` and `tests/test_edge_cases.py`:
1. `|inventory| <= 50` always; quotes only the reducing side at boundary and caps order sizes by remaining headroom.
2. `bid < ask` on every two-sided quote after tick-grid rounding (`0.01`).
3. Zero self-trades (enforced both in quoting and via `OrderBook` STP), non-negative sizes, tick-aligned prices.
4. Byte-identical determinism per RNG seed (`PCG64`).
5. Exact accounting identity: `cash + inventory * mark == reported_pnl` within `1e-9`.
6. Monotonic spread widening with toxicity.

Edge cases tested: empty/one-sided books, zero volatility, crossed incoming market, 10x price gap, stale feed kill-switch + recovery, `NaN`/`Inf` fallback, and Hypothesis property-based fuzzing.

## 6. Benchmarks
Evaluated on **50 held-out seeds per scenario** (`seeds 1000..1049`, `350` ticks/episode, `250` episodes/agent). Params: `max_inv=50`, `gamma_base=8.0`, `tau=5.0`, `ofi_window=40`, `vpin_buckets=12`, `markout_horizon=5`, `hard_tox_threshold=0.58`.

| Agent | Mean PnL | Sharpe | Mean MaxDD | Avg \|Inv\| | Fill Ratio | Adverse Cost | p99 Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive (`+/-2` ticks) | -94.00 | -1.06 | -131.65 | 24.52 | 1.460 | -0.001 | 32.3 us |
| PlainAS (Tox OFF) | +437.29 | 8.97 | -14.68 | 11.31 | 1.197 | -0.183 | 117.6 us |
| **AdversarialMM (Tox ON)** | **+643.86** | **9.27** | **-18.92** | **13.20** | **1.120** | **-0.295** | **127.2 us** |

Toxicity ON outperforms PlainAS across all 5 regimes: calm (`+107.65`), high_vol (`+339.56`), flash_jump (`+195.06`), toxic_burst (`+240.42`), and thin_liquidity (`+150.13`).

## 7. Trade-offs and Scalability
Pure Python achieves `~46 us` median (`~127 us` p99) per-tick latency using $O(1)$ incremental deques in `ToxicityDetector`, easily supporting 10k+ ticks/sec in simulation. At 10x production data rates or full L3 matching, bottlenecks would shift to Python object allocation (`Fill`/`Order`) and per-tick L2 snapshot copying; moving the matching engine and rolling window updates to Cython/Rust with ring buffers would eliminate GC overhead. Real-exchange deployment would also require queue-position modeling, maker/taker fee tiers, and cancel-replace rate-limit budgeting.

## 8. AI Assistance Audit Log
AI assistance was used to scaffold modules, write tests, and draft the Streamlit UI. **Real design bug caught during development:** the initial Avellaneda-Stoikov draft used fixed price-unit `k=20` and absolute `sigma_px`, which over-widened calm spreads past background noise liquidity (`0.06` vs `0.02`) and risked collapsing under 10x price gaps or decaying `T - t` horizons. Converting the formulation to dimensionless relative units with receding horizon `tau` and calibrating online `k` from fill rates resolved both issues, verified by `test_zero_volatility_does_not_collapse_spread`, `test_ten_x_price_gap`, and the 50-seed benchmark.
