# FairMark-HB Benchmark Report (`run` profile)

- **Seeds**: `[100, 101, 102]` | **Bonds**: `850` | **Days**: `140` | **Burn-in excluded**: `30d`
- **Environment**: Python `3.12.10`, NumPy `2.5.5`, LightGBM `4.7.0`, CPUs `16`
- **Manifest**: `config_hash=95f2f66238b2d4ed`, `output_hash=d220cfa6b52c8bfb...`, `git_sha=unknown`

## Generator G1 (Misspecified + Known Nonlinearity)

| Method | Cov 80% | Cov 90% | Cov 95% | Oracle Cov 90% | Width 90 (bps) | Price MAE (bps) | Winkler 90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 Comps + Naive Band | 90.7±0.5% | 93.2±0.8% | 94.4±0.5% | 93.3±0.8% | 210.8±17.2 | 280.1±12.1 | 317.4±30.4 |
| L1 Comps + Static Conformal | 82.2±2.9% | 90.4±0.1% | 95.2±2.5% | 91.0±0.1% | 153.5±11.9 | 280.1±12.1 | 280.3±30.6 |
| L1 Comps + ACI | 80.0±0.1% | 90.0±0.0% | 95.0±0.1% | 90.6±0.4% | 171.9±17.6 | 280.1±12.1 | 295.9±30.5 |
| L1+L2 Hierarchy + Naive Band | 94.9±1.1% | 98.0±0.5% | 98.9±0.3% | 99.3±0.2% | 96.5±5.7 | 107.4±3.4 | 102.5±4.8 |
| L1+L2 Hierarchy + Static Conformal | 83.6±0.6% | 92.0±1.5% | 96.0±1.4% | 95.8±1.0% | 64.6±4.6 | 107.4±3.4 | 78.2±0.9 |
| L1+L2 Hierarchy + ACI | 80.0±0.0% | 90.0±0.1% | 95.0±0.0% | 94.2±0.1% | 62.7±1.9 | 107.4±3.4 | 82.0±1.9 |
| Full (L1+L2+L2.5 ML) + Naive Band | 95.4±0.8% | 98.0±0.6% | 99.0±0.4% | 99.4±0.3% | 94.1±5.8 | 97.6±1.8 | 99.5±4.6 |
| Full (L1+L2+L2.5 ML) + Static Conformal | 80.6±5.0% | 90.2±3.8% | 95.3±1.8% | 95.8±2.6% | 54.5±6.6 | 97.6±1.8 | 69.7±0.1 |
| Full (L1+L2+L2.5 ML) + ACI | 80.1±0.1% | 90.1±0.1% | 95.0±0.2% | 95.2±0.7% | 56.6±2.5 | 97.6±1.8 | 74.5±3.4 |
| LightGBM + CQR (equal budget) | 76.3±2.0% | 87.9±1.9% | 94.4±1.1% | 93.0±1.6% | 70.7±7.2 | 115.8±9.7 | 94.9±6.0 |

### G1 Per-Bucket Breakdown (90% Nominal)

| Bucket | Size (trades) | Full Cov 90% | Full Width | L2 Price MAE | Full Price MAE | CQR Price MAE | Gain vs L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| liquid | 9699 | 90.1±0.3% | 38.4±3.3 | 86.1±3.0 | 73.8±1.0 | 89.8±12.6 | +12.37 |
| semi_liquid | 6814 | 90.0±0.1% | 64.3±5.5 | 119.2±2.9 | 111.7±0.7 | 132.9±10.0 | +7.46 |
| illiquid | 1807 | 89.9±0.2% | 104.2±1.3 | 177.4±10.3 | 172.0±5.7 | 190.8±12.9 | +5.39 |

**G1 ML Diagnostics**: mean `|delta| = 6.37` bps, clip rate `= 22.99%`, fallback/OOD rate `= 6.04%`
- Top ML gain importances: `rating`=0.304, `lagged_market_factor`=0.206, `mu_p`=0.100, `own_age_days`=0.090, `comps_dispersion`=0.078

## Generator G2 (Independent Heavy-Tailed)

| Method | Cov 80% | Cov 90% | Cov 95% | Oracle Cov 90% | Width 90 (bps) | Price MAE (bps) | Winkler 90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 Comps + Naive Band | 84.4±0.6% | 92.2±0.6% | 95.3±1.0% | 93.6±0.4% | 175.3±10.1 | 297.5±43.8 | 233.1±19.6 |
| L1 Comps + Static Conformal | 77.9±6.4% | 89.3±5.4% | 95.0±3.5% | 91.3±5.7% | 159.7±30.6 | 297.5±43.8 | 222.4±18.3 |
| L1 Comps + ACI | 80.0±0.2% | 90.0±0.1% | 95.0±0.1% | 91.7±0.5% | 166.3±15.2 | 297.5±43.8 | 226.0±20.0 |
| L1+L2 Hierarchy + Naive Band | 88.7±1.7% | 93.5±1.9% | 95.8±1.8% | 96.4±3.4% | 104.9±7.6 | 145.6±17.3 | 135.4±14.8 |
| L1+L2 Hierarchy + Static Conformal | 81.0±10.7% | 89.1±6.1% | 94.0±4.6% | 94.0±5.2% | 82.7±28.1 | 145.6±17.3 | 121.5±11.6 |
| L1+L2 Hierarchy + ACI | 80.0±0.3% | 90.0±0.3% | 94.9±0.4% | 94.1±0.8% | 84.5±13.4 | 145.6±17.3 | 117.6±16.0 |
| Full (L1+L2+L2.5 ML) + Naive Band | 89.2±2.2% | 93.7±1.8% | 96.0±1.6% | 96.8±3.3% | 102.3±7.4 | 136.1±18.8 | 131.3±14.9 |
| Full (L1+L2+L2.5 ML) + Static Conformal | 82.5±7.2% | 90.1±4.7% | 94.0±2.0% | 94.9±4.9% | 80.9±27.1 | 136.1±18.8 | 117.2±15.6 |
| Full (L1+L2+L2.5 ML) + ACI | 80.0±0.5% | 90.0±0.2% | 94.8±0.8% | 94.5±0.5% | 79.5±19.3 | 136.1±18.8 | 113.5±18.6 |
| LightGBM + CQR (equal budget) | 73.9±5.2% | 84.9±4.3% | 91.9±2.5% | 90.0±5.5% | 83.6±11.4 | 154.9±37.5 | 137.5±25.7 |

### G2 Per-Bucket Breakdown (90% Nominal)

| Bucket | Size (trades) | Full Cov 90% | Full Width | L2 Price MAE | Full Price MAE | CQR Price MAE | Gain vs L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| liquid | 4515 | 89.9±0.4% | 51.7±19.5 | 112.9±24.9 | 96.1±20.5 | 114.3±32.2 | +16.82 |
| semi_liquid | 7793 | 90.0±0.2% | 75.8±13.4 | 142.0±16.0 | 137.7±13.7 | 157.6±38.2 | +4.26 |
| illiquid | 2255 | 90.1±0.3% | 139.7±30.8 | 224.1±38.5 | 210.8±26.5 | 227.2±37.3 | +13.36 |

**G2 ML Diagnostics**: mean `|delta| = 7.55` bps, clip rate `= 26.91%`, fallback/OOD rate `= 7.88%`
- Top ML gain importances: `liquidity_bucket`=0.234, `lagged_market_factor`=0.191, `mu_p`=0.136, `own_age_days`=0.128, `rating`=0.117

## Shock Recovery (+150 bps on day 75)

- **ACI**: recovers within 3 pts in `301` trades (~`2.4` days); post-shock long-run cov = `90.0±0.2%`
- **Static Conformal**: recovery trades = `inf`; post-shock long-run cov = `64.3±1.3%`

## Latency & Throughput

- Single-bond `quote` (1000 calls): `p50 = 0.361 ms`, `p99 = 0.549 ms`
- Batch `quote_batch` (100000 bonds): `16934 bonds/sec` (`5.91 s`)

## Sanity Check (`include_nonlinear_terms=False` on G1): mean `|delta| = 5.22` bps, MAE gain `= +9.23` bps, clip rate `= 15.24%`, fallback `= 17.83%`
