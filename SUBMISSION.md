**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Ridhima Sharma  
**Institution & Roll Identifier:** 23BAI11404  
**GitHub Repository Link:** https://github.com/RidhimaSharma11404/yubi-challenge-23bai11404  
**Target Commit Hash:** c075efb  

---

## 1. Problem Definition
Thinly traded fixed-income instruments trade infrequently, leaving point marks noisy and uncalibrated across regime shifts. Production valuation requires predicting the next observed trade spread strictly from prior history (`ts < t`), adapting uncertainty to stale anchors and heavy-tailed shocks, and mapping spread bounds deterministically to bond prices without lookahead or latent-state leakage.

## 2. Solution Approach with Use Case
FairMark-HB delivers auditable desk marks, risk bands, and peer provenance for illiquid corporate bonds:
1. **L1 Comps (`src/comps.py`)**: Computes vectorized feature-distance and freshness weights across peer trades strictly `< t` (target excluded), yielding top-`k` mean `mu_comps`, variance `var_comps`, and effective sample size `n_eff`.
2. **L2 Hierarchy (`src/hierarchy.py`)**: Shrinks `(sector, rating)` cell priors toward the global prior and applies conjugate Normal-Normal fusion with L1 comps and age-decayed own-trade anchor (`sigma0^2 + gamma * age`), returning `(mu_p, sd_p)`.
3. **L2.5 ML Residual (`src/residual.py`)**: Walk-forward deterministic LightGBM learns `r = y - mu_p` under a continuous-feature OOD gate (`|z| > 3`), `+/- 1.5 * sd_p` clipping, `min(1, n_eff / 5)` shrinkage, and exact L2 fallback.
4. **L3 Mondrian ACI (`src/conformal.py`)**: Maintains independent unclipped `alpha_t` states per `(observable_bucket, nominal_level)` for long-run marginal coverage.
5. **Deterministic PV (`src/pricing.py`)**: Converts spread intervals to prices (`price_lo = P(spread_hi)`, `price_hi = P(spread_lo)`).

**Trade-off:** Normal-Normal fusion assumes prior/comps independence (`sd_p` is optimistic); L3 conformal absorbs this miscalibration.

## 3. User Interface Design
An offline-capable Streamlit app (`make ui`, `src/app.py`; live demo: https://yubi-challenge-23bai11404-mqp2jrezfwvlyd2ahmpvy2.streamlit.app/) provides four views (**Valuation**, **Stress**, **Calibration**, **Book**) with an interactive **Upload Out-of-Sample CSV** mode and optional **Adversarial Print Guard**.

## 4. System Architecture & Technical Approach
Engine state (`EngineState`) mutates only inside `observe(trade)`, keeping `quote(state, bond, t)` pure. Struct-of-arrays (`BondUniverse`, `TradeTape`) enable chunked `argpartition` + `lexsort` batch pricing (`quote_batch`). Observable buckets (`liquid`, `semi_liquid`, `illiquid`) derive solely from 30-day trailing trade counts and recency. Deterministic LightGBM (`n_estimators=200, lr=0.05, num_leaves=15, min_child_samples=50, n_jobs=1, deterministic=True`) fits small snapshots faster than neural nets, while Mondrian ACI handles non-exchangeable series without MCMC overhead.

## 5. Invariants, Concurrency & Edge Conditions
Automated suites (`tests/`) enforce `I1`–`I13`:
- **I1/I2**: Per-bucket 90% coverage across 3 and 20 seeds; `+150 bps` shock recovery faster than static conformal.
- **I3/I4**: Hypothesis proofs for `lo <= point <= hi`, `price > 0`, and strict spread-price monotonicity.
- **I5/I6/I7**: Posterior `sd <= prior sd`; `sd` non-decreasing with trade age; empty cell returns global prior exactly.
- **I8/I9/I10**: `NoLookaheadStore` raises on `ts >= t`; identical SHA-256 rounded replay hashes; with no comps or no trades, point spread and price are always finite, while interval bounds may be infinite while a bucket has `< 20` calibration scores (tagged `UNCALIBRATED`/`ABSTAIN`). Unrated (`NR`)/unknown CSV ratings conservatively default to `CCC` (`low_evidence`), capping confidence at `LOW`. Optional `--default-unknown-sector` handles unseen sectors under the same cap; optional `--robust-prints` isolates extreme wash prints (`> max(250 bps, 6 * sd_p)`).
- **I11/I12/I13**: Bounded `|delta| <= c * sd_p`; OOD/NaN/`None` match L2 identically; corrupted ML holds ~90% coverage.

## 6. Empirical Benchmarks & Performance Metrics
Measured on `run` profile (`850` bonds, `140` days, seeds `100..102`, `30d` burn-in excluded; Python `3.12.10`, NumPy `2.5.5`, LightGBM `4.7.0`, `16` CPUs):
- **G1 Full+ACI**: `80.1±0.1%` / `90.1±0.1%` / `95.0±0.2%` coverage (Oracle `95.2±0.7%`), width `56.6` bps, Price MAE `97.6` bps (vs L2 `107.4`, L1 `280.1`, LightGBM+CQR `115.8` at `87.9%` cov), Winkler `74.5` (vs CQR `94.9`). Bucket gains vs L2: liquid `+12.37`, semi-liquid `+7.46`, illiquid `+5.39` bps.
- **G2 (Heavy-Tailed) Full+ACI**: `80.0±0.5%` / `90.0±0.2%` / `94.8±0.8%` coverage, Price MAE `136.1` bps (vs CQR `154.9` at `84.9%` cov).
- **20-Seed I1**: `89.99%` / `90.00%` / `90.07%` across liquid/semi/illiquid.
- **Shock (+150 bps step, d=75)**: ACI recovers within 3 pts in `301` trades (`~2.4d`, post-shock `90.0±0.2%`) vs static `inf` (`64.3±1.3%`).
- **Latency/Throughput (machine-dependent)**: `quote` `p50 = 0.361 ms`, `p99 = 0.549 ms`; 100k batch `16,934 bonds/sec` (`5.91 s`).

## 7. Trade-Off Analysis & Scalability Limits
Closed-form Bayesian fusion + symmetric conformal scores trade quantile skewness for determinism and `I5`–`I7` provability; synthetic-only validation leaves real arrival-selection correlation untested. At `10x` scale (`50k` bonds), exact `O(N)` comps scans bottleneck throughput, motivating `(sector, rating)` partitioned ANN indexing with shard-local single-writer ACI state.

## 8. AI Assistance Audit Log (Mandatory)
Constructed with Gemini LLM engineering assistance for code scaffolding, test design, and documentation review; all quantitative logic and invariant checks were independently audited.
- **Bug 1 (`argpartition` tie instability)**: Initial `np.argpartition` risked tie divergence at the `k`-th boundary; resolved via `k+1` partitioning and `np.lexsort((bond_id, dist))` fallback.
- **Bug 2 (Sanity generator scope)**: `include_nonlinear_terms=False` left `tenor_effect`/`coupon_effect` active; isolated in `src/data/generator.py`.
