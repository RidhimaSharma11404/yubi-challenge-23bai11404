# FairMark-HB: Illiquid Bond Valuation & Adaptive Conformal Uncertainty Calibration

Yubi Engineering Campus Challenge — **Problem Statement 2: Illiquid Asset Valuation & Uncertainty Calibration**.

**Live Demo (Streamlit):** https://yubi-challenge-23bai11404-mqp2jrezfwvlyd2ahmpvy2.streamlit.app/ *(deployed from the [`deploy`](../../tree/deploy) branch)*

FairMark-HB predicts credit spreads for thinly traded fixed-income instruments, fuses local comparable-bond evidence with a hierarchical Bayesian prior and a walk-forward LightGBM residual layer, calibrates distribution-free prediction intervals per observable liquidity bucket via Mondrian Adaptive Conformal Inference (ACI), and maps spread intervals to clean prices via deterministic cash-flow discounting.

> **Validation Scope**: All quantitative benchmarks in this repository are validated on **synthetic market generators** (`G1` and `G2`) and report **long-run marginal coverage per liquidity bucket** (not instantaneous, finite-sample, or per-issuer coverage). Real-market validation is out of scope; an unseen-data CSV loader & CLI are provided for out-of-sample evaluation.

---

## Architecture Flow

```text
  Observable Universe & Trade Tape (strictly ts < t)
         │
         ├──► L1 Comps (src/comps.py)
         │       Top-k distance + freshness weights, self-excluded, n_eff
         │
         ├──► L2 Hierarchical Bayes (src/hierarchy.py)
         │       (sector, rating) cell prior shrunk to global prior
         │       + Normal-Normal conjugate fusion with own-trade age decay
         │       ─► (mu_p, sd_p)
         │
         ├──► L2.5 ML Residual (src/residual.py)
         │       Walk-forward deterministic LightGBM on r = y - mu_p
         │       Safety envelope: continuous-only OOD gate (|z| > 3),
         │       clip +/- c*sd_p, shrink min(1, n_eff/n0), exact L2 fallback
         │       ─► mu_a
         │
         ├──► L3 Mondrian ACI (src/conformal.py)
         │       Unclipped alpha_t per (observable_bucket, nominal_level)
         │       Normalized score |y - mu_a| / max(sd_p, floor)
         │       ─► [spread_lo, spread_point, spread_hi]
         │
         └──► Deterministic PV Engine (src/pricing.py)
                 Cash-flow schedule (ACT/365, ACT/360, 30/360) + zero curve
                 ─► [price(spread_hi), price(mu_a), price(spread_lo)]
```

---

## Core Design Decisions (Section 1)

1. **Calibration Target (`y`)**:
   - **Primary (production-faithful)**: Conformal scores and headline coverage evaluate against the **next observed trade spread** of a bond, predicted strictly from information before that trade (`timestamp < t`). That trade is excluded from L1 comps, own-trade anchor, and ML training for that prediction.
   - **Diagnostic (oracle)**: Latent true spread coverage is reported separately for synthetic diagnostics only; it over-covers because observation noise widens intervals.
   - **Consequence**: Illiquid buckets receive fewer observations per day, so **Mondrian pooling** across bonds within each observable bucket keeps ACI responsive.
2. **ACI vs. Gibbs & Candes (2021) Theorem**:
   - `alpha_t` is kept **unclipped** in state; intervals return `+inf` when `alpha_t <= 0` (or `< 20` calibration scores) and `min(scores)` when `alpha_t >= 1`.
   - Each `(bucket, nominal_level)` maintains an independent ACI state so `80% / 90% / 95%` levels do not interfere.
   - With `alpha = 0.10` and `eta = 0.02`, the worst-case theoretical bound is `(max(alpha_1, 1 - alpha_1) + eta) / (eta * T) = 46 / T` (`9.2` points at `T = 500`); tight `<= 2`-point coverage gaps on held-out seeds are **empirical results**, not a finite-sample theorem claim.
3. **Leakage & Measurement Rules**:
   - **Observable-only buckets**: `liquid`, `semi_liquid`, and `illiquid` are computed solely from trailing observable trade counts (`30d`) and days since last trade (`EngineState` never sees `LatentTruth`).
   - **Strict causality**: All priors, comps, ML snapshots, and ACI scores use data strictly before query time (`timestamp < t`, enforced by `NoLookaheadStore` in invariant `I8`).
   - **Burn-in**: The first `30` days (and `< 20`-score uncalibrated `+inf` intervals) are excluded from headline coverage/width/MAE metrics.
   - **Naive band baseline**: Defined explicitly as `point +/- z * global_residual_sd`, where `global_residual_sd` is estimated strictly from past observed residuals of that point estimator.

---

## Run Commands & Profiles

| Profile | Command | Scope | Purpose |
|---|---|---|---|
| `run` (Docker) | `make run` | `850` bonds, `140` days, `3` held-out seeds (`100..102`), G1+G2, ML refit `25d` | Offline containerized grader verification (`docker build` + `docker run --network none`) + fast tests; committed output in `docs/results/` |
| `run-local` | `make run-local` | Same as `run` | Local development execution without Docker |
| `full` | `make full` | `5,000` bonds, `250` days, `20` held-out seeds (`100..119`), ML refit `5d` | Optional larger benchmark (`docs/results/` currently holds the `run` profile output) |
| Fast tests | `make test` | Unit, edge, `I1` (3-seed), `I2` shock, `I3..I12` | Fast invariant verification (`< 30s`) |
| Slow tests | `make test-slow` | `I1` (20-seed) + `I13` corrupted ML | Heavy statistical & adversarial stress checks |
| Lint & types | `make lint` | `ruff` + non-strict `mypy src` | Static quality gate |
| UI (optional) | `make ui` | Streamlit explorer ([live demo](https://yubi-challenge-23bai11404-mqp2jrezfwvlyd2ahmpvy2.streamlit.app/)) | Interactive bond quote, comps, shock slider, drift alarm, CSV upload & print guard |

---

## Unseen Data CLI & CSV Schema

Run FairMark-HB on any out-of-sample CSV bond universe and trade tape:

```bash
python -m src.cli quote-csv --bonds bonds.csv --trades trades.csv --out quotes.csv \
  [--as-of T] [--default-unknown-sector Industrials] [--robust-prints]
```

- `--as-of T`: quotes the entire `bonds.csv` universe at timestamp `T` after replaying all trades `< T`.
- `--default-unknown-sector SECTOR`: optional fallback sector for unseen sector names (flagged `low_evidence`; omitted by default so invalid sectors quarantine cleanly to `rejected_rows.csv`).
- `--robust-prints`: enables [`PrintGuardConfig`](src/config.py) to quarantine extreme isolated outlier prints before updating bond/peer anchors.
- **`bonds.csv`**: `bond_id` (int), `issuer_id` (int), `sector` (0..5, canonical names in `SECTOR_NAMES`, or common aliases such as `Finance`, `Tech`, `Oil & Gas`, `Health Care`), `rating` (0..6, `AAA..CCC` with optional `+/-` notches, or `NR`/unknown mapped to `CCC` as `low_evidence`), `tenor_years` (float), `coupon_pct` (float), optional `day_count` (`ACT/365|ACT/360|30/360`).
- **`trades.csv`**: `bond_id` (int), `timestamp` (float), `spread_bps` (float), optional `event_seq` (int).
- **`quotes.csv` (output)**: `event_seq` / `observed_spread_bps` (chronological mode), `timestamp`, `bond_id`, `bucket`, `spread_lo_bps`, `spread_point_bps`, `spread_hi_bps`, `price_lo`, `price_point`, `price_hi`, `mu_comps_bps`, `mu_p_bps`, `sd_p_bps`, `delta_ml_bps`, `n_eff`, `abstain`, `low_evidence`, `confidence_tag`, `ml_clipped`, `ml_rejected`, `layers_fired`.

---

## Batch Throughput & CI Verification

- **Linear chunked `quote_batch` scaling** (machine-dependent local Windows run, `1,000`-bond universe, `t = 60.0`):
  - `1,000` queries: `0.072 s` (`13,797 bonds/sec`)
  - `10,000` queries: `0.744 s` (`13,433 bonds/sec`)
  - `50,000` queries: `3.554 s` (`14,067 bonds/sec`)
- **CI (`.github/workflows/ci.yml` on `ubuntu-latest`):** Cold Docker build + offline `--network none` run completed in `83 s` (`<= 180 s`), followed by `ruff`, `mypy`, and full `pytest` (including `@pytest.mark.slow`) in `80 s`.
