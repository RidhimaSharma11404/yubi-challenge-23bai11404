"""End-to-end simulation, ablation harness, shock evaluation, and latency benchmarks.

All headline metrics evaluate coverage on `y_obs` (next observed trade spread)
predicted strictly from information before `t`, excluding the burn-in window.
Oracle latent-truth coverage (`y_true`) is reported solely as a diagnostic.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from src.baselines import LGBMCQRBaseline, NaiveBandTracker, StaticConformalTracker
from src.config import BUCKET_NAMES, EngineConfig
from src.conformal import MondrianACI, conformal_quantile
from src.data.generator import G1Config, generate_g1
from src.data.world import SyntheticWorld, TradeEvent
from src.engine import EngineState, Quote, observe, quote, quote_batch, refit_ml
from src.pricing import prices_from_spreads_same_bond
from src.residual import FEATURE_NAMES

_DEFAULT_ENGINE_CFG = EngineConfig()

POINT_ENGINES: tuple[str, ...] = ("comps_only", "comps_plus_hierarchy", "full_hb_ml")
INTERVAL_METHODS: tuple[str, ...] = ("naive_band", "static_conformal", "aci")


@dataclass
class MethodBucketStats:
    """Accumulated post-burn-in evaluation arrays for one (method, bucket)."""

    y_obs: list[float]
    y_true: list[float]
    point: list[float]
    price_err_bps: list[float]
    lo_by_lvl: dict[float, list[float]]
    hi_by_lvl: dict[float, list[float]]

    @classmethod
    def empty(cls, levels: tuple[float, ...]) -> MethodBucketStats:
        return cls(
            y_obs=[],
            y_true=[],
            point=[],
            price_err_bps=[],
            lo_by_lvl={lvl: [] for lvl in levels},
            hi_by_lvl={lvl: [] for lvl in levels},
        )


@dataclass
class SeedEvalResult:
    """Evaluation summary for a single synthetic world seed."""

    generator_name: str
    seed: int
    n_bonds: int
    n_days: int
    row_metrics: dict[str, dict[str, dict[str, float]]]  # row_name -> scope -> metric_dict
    ml_diagnostics: dict[str, Any]
    post_shock_traces: dict[str, list[tuple[float, int, int]]]  # method -> [(day, hit_static, hit_aci)]


def _winkler_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float) -> float:
    finite = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(y)
    if not np.any(finite):
        return float("nan")
    lo_f, hi_f, y_f = lo[finite], hi[finite], y[finite]
    width = hi_f - lo_f
    below = np.maximum(0.0, lo_f - y_f)
    above = np.maximum(0.0, y_f - hi_f)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def _summarize_bucket(stats: MethodBucketStats, levels: tuple[float, ...]) -> dict[str, float]:
    n = len(stats.y_obs)
    if n == 0:
        out: dict[str, float] = {
            "n": 0.0,
            "spread_mae_bps": float("nan"),
            "price_mae_bps": float("nan"),
            "mean_width_90": float("nan"),
            "winkler_90": float("nan"),
            "oracle_cov_90": float("nan"),
        }
        for lvl in levels:
            out[f"cov_{int(round(lvl * 100))}"] = float("nan")
        return out

    y = np.asarray(stats.y_obs, dtype=np.float64)
    yt = np.asarray(stats.y_true, dtype=np.float64)
    pt = np.asarray(stats.point, dtype=np.float64)
    perr = np.asarray(stats.price_err_bps, dtype=np.float64)

    res: dict[str, float] = {
        "n": float(n),
        "spread_mae_bps": float(np.mean(np.abs(y - pt))),
        "price_mae_bps": float(np.mean(perr)),
    }
    for lvl in levels:
        lo = np.asarray(stats.lo_by_lvl[lvl], dtype=np.float64)
        hi = np.asarray(stats.hi_by_lvl[lvl], dtype=np.float64)
        cov = float(np.mean((y >= lo) & (y <= hi)))
        res[f"cov_{int(round(lvl * 100))}"] = cov
        if abs(lvl - 0.90) < 1e-6:
            finite = np.isfinite(lo) & np.isfinite(hi)
            res["mean_width_90"] = float(np.mean(hi[finite] - lo[finite])) if np.any(finite) else float("inf")
            res["winkler_90"] = _winkler_score(lo, hi, y, 0.10)
            res["oracle_cov_90"] = float(np.mean((yt >= lo) & (yt <= hi)))
    return res


def _merge_stats(buckets: dict[str, MethodBucketStats], levels: tuple[float, ...]) -> MethodBucketStats:
    merged = MethodBucketStats.empty(levels)
    for b_stats in buckets.values():
        merged.y_obs.extend(b_stats.y_obs)
        merged.y_true.extend(b_stats.y_true)
        merged.point.extend(b_stats.point)
        merged.price_err_bps.extend(b_stats.price_err_bps)
        for lvl in levels:
            merged.lo_by_lvl[lvl].extend(b_stats.lo_by_lvl[lvl])
            merged.hi_by_lvl[lvl].extend(b_stats.hi_by_lvl[lvl])
    return merged


def evaluate_world(
    world: SyntheticWorld,
    cfg: EngineConfig = _DEFAULT_ENGINE_CFG,
    ml_refit_every_days: int = 20,
    burn_in_days: int = 30,
    run_baselines: bool = True,
    shock_day: int | None = None,
    shock_only: bool = False,
) -> SeedEvalResult:
    """Run causal day-by-day replay on `world` and score all ablation & baseline rows."""
    state = EngineState(world.universe, cfg)
    levels = cfg.conformal.levels

    # Group trade indices by integer day (already sorted in TradeTape)
    trades = world.trades
    u = world.universe
    m_trades = trades.n_trades
    day_ints = trades.timestamp.astype(np.int64)
    day_boundaries: dict[int, tuple[int, int]] = {}
    if m_trades > 0:
        unique_days, start_idx, counts = np.unique(
            day_ints, return_index=True, return_counts=True
        )
        for d_val, s_i, c_i in zip(unique_days, start_idx, counts, strict=True):
            day_boundaries[int(d_val)] = (int(s_i), int(s_i + c_i))

    # Auxiliary interval trackers for ablation rows
    active_engines = ("full_hb_ml",) if shock_only else POINT_ENGINES
    aux_aci: dict[str, MondrianACI] = (
        {}
        if (not run_baselines or shock_only)
        else {pe: MondrianACI(cfg.conformal) for pe in ("comps_only", "comps_plus_hierarchy")}
    )
    naive_trackers: dict[str, NaiveBandTracker] = (
        {pe: NaiveBandTracker(levels=levels) for pe in active_engines}
        if (run_baselines and not shock_only)
        else {}
    )
    static_trackers: dict[str, StaticConformalTracker] = (
        {pe: StaticConformalTracker(cfg=cfg.conformal) for pe in active_engines}
        if run_baselines
        else {}
    )
    cqr_baseline = (
        LGBMCQRBaseline(cfg.residual, cfg.conformal) if (run_baselines and not shock_only) else None
    )

    if shock_only:
        row_names = ["full_hb_ml__static_conformal", "full_hb_ml__aci"]
    elif run_baselines:
        row_names = [f"{pe}__{im}" for pe in POINT_ENGINES for im in INTERVAL_METHODS] + [
            "lgbm_cqr"
        ]
    else:
        row_names = ["full_hb_ml__aci"]

    stats_map: dict[str, dict[str, MethodBucketStats]] = {
        rn: {b: MethodBucketStats.empty(levels) for b in BUCKET_NAMES} for rn in row_names
    }

    # ML diagnostics accumulators (post-burn-in)
    abs_deltas: list[float] = []
    clip_flags: list[bool] = []
    reject_flags: list[bool] = []
    eval_features: list[np.ndarray] = []
    eval_st_terms: list[float] = []
    eval_lp_terms: list[float] = []

    shock_trace_rows: list[tuple[float, int, int]] = []
    frozen_static = False

    for d in range(world.n_days):
        if run_baselines and (not frozen_static) and d >= burn_in_days:
            for st in static_trackers.values():
                st.freeze_calibration()
            state.calibrate_tag_thresholds()
            frozen_static = True

        # Walk-forward refit strictly on < d - lag
        if d >= 15 and (d % max(1, ml_refit_every_days) == 0):
            refit_ml(state, float(d))
            if cqr_baseline is not None and d >= burn_in_days:
                cqr_baseline.refit(float(d))
        if d == burn_in_days and cqr_baseline is not None and not cqr_baseline.is_fitted:
            cqr_baseline.refit(float(d))

        if d not in day_boundaries:
            continue

        s_idx, e_idx = day_boundaries[d]
        day_bond_ids = trades.bond_id[s_idx:e_idx]
        day_bond_indices = np.array(
            [state.bond_id_to_idx[int(bid)] for bid in day_bond_ids], dtype=np.int64
        )
        day_ts = float(d)

        # Quote ALL trades of day `d` BEFORE observing any trade of day `d` (zero same-day leakage)
        batch_q = quote_batch(state, day_bond_indices, t=day_ts)
        cqr_med_batch: np.ndarray | None = None
        cqr_bounds_batch: dict[float, tuple[np.ndarray, np.ndarray]] | None = None
        if cqr_baseline is not None and d >= burn_in_days:
            cqr_med_batch, cqr_bounds_batch = cqr_baseline.predict_batch(
                batch_q.features, fallback_points=batch_q.mu_p
            )

        prior_g_mean, prior_g_var = state.hierarchy_stats.global_prior(cfg.hierarchy)
        prior_g_sd = math.sqrt(prior_g_var)

        # Precompute day-level conformal quantile multipliers & naive half-widths once per day
        q_mult_full = {
            (b, lvl): state.conformal.get_radius_multiplier(b, lvl)
            for b in BUCKET_NAMES
            for lvl in levels
        }
        q_mult_aux = (
            {
                (pe, b, lvl): aux_aci[pe].get_radius_multiplier(b, lvl)
                for pe in ("comps_only", "comps_plus_hierarchy")
                for b in BUCKET_NAMES
                for lvl in levels
            }
            if (run_baselines and not shock_only)
            else {}
        )
        static_q_mult = (
            {
                (b, lvl): (
                    static_trackers["full_hb_ml"]._frozen_q[(b, lvl)]
                    if static_trackers["full_hb_ml"].frozen
                    and (b, lvl) in static_trackers["full_hb_ml"]._frozen_q
                    else conformal_quantile(
                        static_trackers["full_hb_ml"].cal_scores[b],
                        1.0 - lvl,
                        cfg.conformal.min_scores_for_finite,
                    )
                )
                for b in BUCKET_NAMES
                for lvl in levels
            }
            if run_baselines
            else {}
        )
        scale_floor = cfg.conformal.score_scale_floor

        for local_i in range(e_idx - s_idx):
            g_i = s_idx + local_i
            b_idx = int(day_bond_indices[local_i])
            b_id = int(day_bond_ids[local_i])
            y_obs = float(trades.spread_bps[g_i])
            y_true = float(world.truth.true_spread_at_trade[g_i])
            bucket = batch_q.buckets[local_i]
            tenor = float(u.tenor_years[b_idx])
            coupon = float(u.coupon_pct[b_idx])

            mu_comps_raw = float(batch_q.mu_comps[local_i])
            mu_comps = mu_comps_raw if math.isfinite(mu_comps_raw) else prior_g_mean
            sd_comps = (
                max(float(batch_q.sd_p[local_i]), 1.0)
                if math.isfinite(mu_comps_raw)
                else prior_g_sd
            )
            mu_p = float(batch_q.mu_p[local_i])
            sd_p = float(batch_q.sd_p[local_i])
            mu_a = float(batch_q.mu_a[local_i])
            feat = batch_q.features[local_i]

            # 1. Full engine ACI bounds
            scale_full = max(sd_p, scale_floor)
            aci_bounds_full: dict[float, tuple[float, float]] = {}
            for lvl in levels:
                qm = q_mult_full[(bucket, lvl)]
                if math.isinf(qm):
                    aci_bounds_full[lvl] = (-float("inf"), float("inf"))
                else:
                    hw = qm * scale_full
                    aci_bounds_full[lvl] = (mu_a - hw, mu_a + hw)

            # 2. Baseline predictions (purely before observing trade g_i)
            pe_points: dict[str, float] = {"full_hb_ml": mu_a}
            pe_scales: dict[str, float] = {"full_hb_ml": sd_p}
            if not shock_only:
                pe_points["comps_only"] = mu_comps
                pe_points["comps_plus_hierarchy"] = mu_p
                pe_scales["comps_only"] = sd_comps
                pe_scales["comps_plus_hierarchy"] = sd_p

            all_bounds: dict[str, dict[float, tuple[float, float]]] = {
                "full_hb_ml__aci": aci_bounds_full
            }
            if run_baselines and (d >= burn_in_days or not shock_only):
                if shock_only:
                    if d >= burn_in_days:
                        all_bounds["full_hb_ml__static_conformal"] = {
                            lvl: (
                                (-float("inf"), float("inf"))
                                if math.isinf(static_q_mult[(bucket, lvl)])
                                else (
                                    mu_a - static_q_mult[(bucket, lvl)] * scale_full,
                                    mu_a + static_q_mult[(bucket, lvl)] * scale_full,
                                )
                            )
                            for lvl in levels
                        }
                else:
                    for pe in ("comps_only", "comps_plus_hierarchy"):
                        sc_pe = max(pe_scales[pe], scale_floor)
                        pt_pe = pe_points[pe]
                        all_bounds[f"{pe}__aci"] = {
                            lvl: (
                                (-float("inf"), float("inf"))
                                if math.isinf(q_mult_aux[(pe, bucket, lvl)])
                                else (
                                    pt_pe - q_mult_aux[(pe, bucket, lvl)] * sc_pe,
                                    pt_pe + q_mult_aux[(pe, bucket, lvl)] * sc_pe,
                                )
                            )
                            for lvl in levels
                        }
                    if d >= burn_in_days:
                        for pe in POINT_ENGINES:
                            all_bounds[f"{pe}__naive_band"] = {
                                lvl: naive_trackers[pe].predict_bounds(pe_points[pe], lvl)
                                for lvl in levels
                            }
                            all_bounds[f"{pe}__static_conformal"] = {
                                lvl: static_trackers[pe].predict_bounds(
                                    bucket, pe_points[pe], pe_scales[pe], lvl
                                )
                                for lvl in levels
                            }
                        assert cqr_med_batch is not None and cqr_bounds_batch is not None
                        pe_points["lgbm_cqr"] = float(cqr_med_batch[local_i])
                        all_bounds["lgbm_cqr"] = {
                            lvl: (
                                float(cqr_bounds_batch[lvl][0][local_i]),
                                float(cqr_bounds_batch[lvl][1][local_i]),
                            )
                            for lvl in levels
                        }

            # 3. Record evaluation metrics strictly post-burn-in
            if d >= burn_in_days:
                if shock_day is not None and d >= shock_day:
                    lo_s, hi_s = all_bounds["full_hb_ml__static_conformal"][0.90]
                    lo_a, hi_a = all_bounds["full_hb_ml__aci"][0.90]
                    shock_trace_rows.append(
                        (
                            day_ts,
                            1 if (lo_s <= y_obs <= hi_s) else 0,
                            1 if (lo_a <= y_obs <= hi_a) else 0,
                        )
                    )

                if not shock_only:
                    # Compute all point-engine PVs + y_obs PV in one vectorized call
                    pe_keys = list(pe_points.keys())
                    sp_vec = np.array([y_obs] + [pe_points[k] for k in pe_keys], dtype=np.float64)
                    pv_vec = prices_from_spreads_same_bond(sp_vec, tenor, coupon, cfg.pricing)
                    p_obs = float(pv_vec[0])
                    par_scale = 10000.0 / cfg.pricing.face_value
                    pe_price_err = {
                        pe_k: abs(float(pv_vec[idx_k + 1]) - p_obs) * par_scale
                        for idx_k, pe_k in enumerate(pe_keys)
                    }
                    for rn in row_names:
                        pe_key = "lgbm_cqr" if rn == "lgbm_cqr" else rn.split("__", maxsplit=1)[0]
                        pt = pe_points[pe_key]
                        bs = stats_map[rn][bucket]
                        bs.y_obs.append(y_obs)
                        bs.y_true.append(y_true)
                        bs.point.append(pt)
                        bs.price_err_bps.append(pe_price_err[pe_key])
                        for lvl in levels:
                            lo_l, hi_l = all_bounds[rn][lvl]
                            bs.lo_by_lvl[lvl].append(lo_l)
                            bs.hi_by_lvl[lvl].append(hi_l)

                abs_deltas.append(abs(float(batch_q.delta[local_i])))
                clip_flags.append(bool(batch_q.ml_clipped[local_i]))
                reject_flags.append(bool(batch_q.ml_rejected[local_i]))
                if len(eval_features) < 2000:
                    eval_features.append(feat)
                    eval_st_terms.append(float(world.truth.true_sector_tenor_at_trade[g_i]))
                    eval_lp_terms.append(float(world.truth.true_liq_premium_at_trade[g_i]))

            # 4. Update engine & baseline states AFTER scoring
            issued_proxy = Quote(
                bond_id=b_id,
                t=day_ts,
                bucket=bucket,
                spread_lo=aci_bounds_full[cfg.conformal.headline_level][0],
                spread_point=mu_a,
                spread_hi=aci_bounds_full[cfg.conformal.headline_level][1],
                price_lo=0.0,
                price_point=0.0,
                price_hi=0.0,
                bounds_by_level=aci_bounds_full,
                mu_comps=mu_comps_raw,
                mu_p=mu_p,
                sd_p=sd_p,
                mu_a=mu_a,
                delta=float(batch_q.delta[local_i]),
                n_eff=float(batch_q.n_eff[local_i]),
                comps_dispersion=0.0,
                comp_bond_ids=np.empty(0, dtype=np.int64),
                comp_weights=np.empty(0, dtype=np.float64),
                own_trade_spread=None,
                own_trade_age_days=None,
                layers_fired=(),
                ml_clipped=bool(batch_q.ml_clipped[local_i]),
                ml_rejected=bool(batch_q.ml_rejected[local_i]),
                ml_reject_reason="",
                abstain=bool(batch_q.abstain[local_i]),
                confidence_tag="",
                is_infinite_interval=False,
            )
            observe(
                state=state,
                trade=TradeEvent(
                    event_seq=int(trades.event_seq[g_i]),
                    bond_id=b_id,
                    timestamp=day_ts,
                    spread_bps=y_obs,
                ),
                issued_quote=issued_proxy,
                snapshot_features=feat,
                record_calibration_sd=(d < burn_in_days),
            )
            if run_baselines:
                if shock_only:
                    static_trackers["full_hb_ml"].observe(bucket, y_obs, mu_a, sd_p)
                else:
                    for pe in ("comps_only", "comps_plus_hierarchy"):
                        aux_aci[pe].observe(
                            bucket=bucket,
                            y_spread=y_obs,
                            mu_a=pe_points[pe],
                            sd_p=pe_scales[pe],
                            issued_bounds_by_level=all_bounds[f"{pe}__aci"],
                        )
                    for pe in POINT_ENGINES:
                        naive_trackers[pe].observe(y_obs, pe_points[pe])
                        static_trackers[pe].observe(bucket, y_obs, pe_points[pe], pe_scales[pe])
                    assert cqr_baseline is not None
                    cqr_baseline.add_row(feat, y_obs, day_ts)

    row_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for rn in row_names:
        row_metrics[rn] = {}
        for b in BUCKET_NAMES:
            row_metrics[rn][b] = _summarize_bucket(stats_map[rn][b], levels)
        row_metrics[rn]["overall"] = _summarize_bucket(_merge_stats(stats_map[rn], levels), levels)

    # Partial dependence & feature importance diagnostics
    importances = state.residual_model.feature_importances()
    pdp_summary: dict[str, Any] = {}
    if state.residual_model.is_fitted and eval_features:
        X_ref = np.vstack(eval_features)
        tenor_grid = np.linspace(2.0, 28.0, 7)
        neff_grid = np.linspace(0.5, 14.0, 7)
        pdp_summary = {
            "tenor_grid": tenor_grid.tolist(),
            "tenor_pdp": state.residual_model.partial_dependence(
                X_ref, "tenor_years", tenor_grid
            ).tolist(),
            "neff_grid": neff_grid.tolist(),
            "neff_pdp": state.residual_model.partial_dependence(
                X_ref, "n_eff", neff_grid
            ).tolist(),
            "true_liq_premium_corr_with_neff": float(
                np.corrcoef(X_ref[:, FEATURE_NAMES.index("n_eff")], np.array(eval_lp_terms))[0, 1]
            )
            if np.std(eval_lp_terms) > 1e-6
            else 0.0,
        }

    ml_diag = {
        "mean_abs_delta_bps": float(np.mean(abs_deltas)) if abs_deltas else 0.0,
        "clip_rate": float(np.mean(clip_flags)) if clip_flags else 0.0,
        "fallback_rate": float(np.mean(reject_flags)) if reject_flags else 0.0,
        "feature_importances": importances,
        "pdp": pdp_summary,
        "n_train_rows_final": state.residual_model.n_train_rows,
    }

    return SeedEvalResult(
        generator_name=world.truth.generator_name,
        seed=world.seed,
        n_bonds=u.n_bonds,
        n_days=world.n_days,
        row_metrics=row_metrics,
        ml_diagnostics=ml_diag,
        post_shock_traces={"full_hb_ml": shock_trace_rows},
    )


def _mean_and_ci95(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    n = arr.size
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    if n == 1:
        return mean, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    return mean, t_crit * se


def aggregate_seed_results(results: list[SeedEvalResult]) -> dict[str, Any]:
    """Aggregate metrics across seeds into mean and 95% CI half-widths."""
    if not results:
        return {}
    row_names = list(results[0].row_metrics.keys())
    scopes = list(BUCKET_NAMES) + ["overall"]
    metric_keys = list(results[0].row_metrics[row_names[0]]["overall"].keys())

    agg: dict[str, Any] = {}
    for rn in row_names:
        agg[rn] = {}
        for sc in scopes:
            agg[rn][sc] = {}
            for mk in metric_keys:
                vals = [r.row_metrics[rn][sc][mk] for r in results]
                m, ci = _mean_and_ci95(vals)
                agg[rn][sc][mk] = {"mean": m, "ci95": ci}

    # Aggregate ML diagnostics
    ml_agg = {
        "mean_abs_delta_bps": _mean_and_ci95(
            [r.ml_diagnostics["mean_abs_delta_bps"] for r in results]
        ),
        "clip_rate": _mean_and_ci95([r.ml_diagnostics["clip_rate"] for r in results]),
        "fallback_rate": _mean_and_ci95([r.ml_diagnostics["fallback_rate"] for r in results]),
        "feature_importances_mean": {
            fn: float(
                np.mean([r.ml_diagnostics["feature_importances"].get(fn, 0.0) for r in results])
            )
            for fn in FEATURE_NAMES
        },
        "pdp_sample": results[0].ml_diagnostics.get("pdp", {}),
    }
    return {"rows": agg, "ml_diagnostics": ml_agg, "n_seeds": len(results)}


def run_shock_experiment(
    cfg: EngineConfig = _DEFAULT_ENGINE_CFG,
    seeds: tuple[int, ...] = (100, 101, 102),
    n_bonds: int = 800,
    n_days: int = 150,
    shock_day: int = 75,
    shock_bps: float = 150.0,
    rolling_window: int = 200,
    tolerance_pts: float = 0.03,
) -> dict[str, Any]:
    """Evaluate I2 shock recovery: static split conformal vs Mondrian ACI after +150 bps shock."""
    static_traces: list[np.ndarray] = []
    aci_traces: list[np.ndarray] = []
    static_lr_covs: list[float] = []
    aci_lr_covs: list[float] = []

    for seed in seeds:
        world = generate_g1(
            G1Config(
                n_bonds=n_bonds,
                n_days=n_days,
                seed=seed,
                shock_day=shock_day,
                shock_bps=shock_bps,
                shock_vol_mult=1.8,
            )
        )
        res = evaluate_world(
            world=world,
            cfg=cfg,
            ml_refit_every_days=20,
            burn_in_days=30,
            run_baselines=True,
            shock_day=shock_day,
            shock_only=True,
        )
        trace = res.post_shock_traces["full_hb_ml"]
        if not trace:
            continue
        s_hits = np.array([row[1] for row in trace], dtype=np.float64)
        a_hits = np.array([row[2] for row in trace], dtype=np.float64)
        static_lr_covs.append(float(np.mean(s_hits)))
        aci_lr_covs.append(float(np.mean(a_hits)))
        if s_hits.size >= rolling_window:
            kernel = np.ones(rolling_window, dtype=np.float64) / rolling_window
            static_traces.append(np.convolve(s_hits, kernel, mode="valid"))
            aci_traces.append(np.convolve(a_hits, kernel, mode="valid"))

    min_len = min((len(t) for t in aci_traces), default=0)
    aci_trades_to_recover = float("inf")
    static_trades_to_recover = float("inf")
    static_min_roll_cov = float("nan")
    aci_min_roll_cov = float("nan")
    if min_len > 0:
        mean_aci_roll = np.mean([t[:min_len] for t in aci_traces], axis=0)
        mean_stat_roll = np.mean([t[:min_len] for t in static_traces], axis=0)
        static_min_roll_cov = float(np.min(mean_stat_roll))
        aci_min_roll_cov = float(np.min(mean_aci_roll))
        target = 0.90

        # Find first rolling index after initial dip where coverage returns within tolerance
        aci_rec = np.flatnonzero(np.abs(mean_aci_roll - target) <= tolerance_pts)
        # Skip first few points if pre-dip hasn't dropped yet; require after minimum or >= 20 steps
        dip_end_aci = int(np.argmin(mean_aci_roll[: min(min_len, 400)]))
        after_dip_aci = aci_rec[aci_rec >= dip_end_aci]
        if after_dip_aci.size > 0:
            aci_trades_to_recover = float(after_dip_aci[0] + rolling_window)

        dip_end_stat = int(np.argmin(mean_stat_roll[: min(min_len, 400)]))
        stat_rec = np.flatnonzero(np.abs(mean_stat_roll - target) <= tolerance_pts)
        after_dip_stat = stat_rec[stat_rec >= dip_end_stat]
        if after_dip_stat.size > 0:
            static_trades_to_recover = float(after_dip_stat[0] + rolling_window)

    # Convert approximate trades to approximate days based on average daily post-shock trade rate
    total_post_days = max(1, n_days - shock_day)
    avg_trades_per_day = (
        float(np.mean([len(t) for t in aci_traces])) + rolling_window
    ) / total_post_days if aci_traces else 1.0

    aci_days_to_recover = (
        aci_trades_to_recover / max(avg_trades_per_day, 1.0)
        if math.isfinite(aci_trades_to_recover)
        else float("inf")
    )
    static_days_to_recover = (
        static_trades_to_recover / max(avg_trades_per_day, 1.0)
        if math.isfinite(static_trades_to_recover)
        else float("inf")
    )

    aci_lr_mean, aci_lr_ci = _mean_and_ci95(aci_lr_covs)
    stat_lr_mean, stat_lr_ci = _mean_and_ci95(static_lr_covs)

    return {
        "shock_day": shock_day,
        "shock_bps": shock_bps,
        "rolling_window": rolling_window,
        "tolerance_pts": tolerance_pts,
        "aci_trades_to_recover": aci_trades_to_recover,
        "static_trades_to_recover": static_trades_to_recover,
        "aci_days_to_recover": aci_days_to_recover,
        "static_days_to_recover": static_days_to_recover,
        "aci_long_run_cov": aci_lr_mean,
        "aci_long_run_ci95": aci_lr_ci,
        "static_long_run_cov": stat_lr_mean,
        "static_long_run_ci95": stat_lr_ci,
        "static_min_roll_cov": static_min_roll_cov,
        "aci_min_roll_cov": aci_min_roll_cov,
    }


def benchmark_latency_and_throughput(
    cfg: EngineConfig = _DEFAULT_ENGINE_CFG,
    seed: int = 100,
    n_single_quotes: int = 1000,
    batch_size: int = 100_000,
) -> dict[str, float]:
    """Warm-up and measure single-bond p50/p99 latency and 100k-bond batch throughput."""
    world = generate_g1(G1Config(n_bonds=1000, n_days=35, seed=seed))
    state = EngineState(world.universe, cfg)

    trades = world.trades
    for i in range(trades.n_trades):
        ev = trades.event_at(i)
        idx = state.bond_id_to_idx[ev.bond_id]
        b_spec = world.universe.bond_spec(idx)
        q = quote(state, b_spec, ev.timestamp)
        snap = np.array(
            [
                q.n_eff,
                q.comps_dispersion,
                float(q.own_trade_age_days)
                if q.own_trade_age_days is not None
                else cfg.hierarchy.max_own_age_days,
                float(b_spec.rating),
                b_spec.tenor_years,
                float(b_spec.sector),
                0.0 if q.bucket == "liquid" else (1.0 if q.bucket == "semi_liquid" else 2.0),
                state.lagged_market_factor(ev.timestamp),
                q.mu_p,
                q.sd_p,
            ],
            dtype=np.float64,
        )
        observe(state, ev, issued_quote=q, snapshot_features=snap)
    refit_ml(state, 36.0)

    t_query = 36.0
    # Warm-up
    for idx in range(50):
        quote(state, world.universe.bond_spec(idx), t_query)

    latencies_ms = np.empty(n_single_quotes, dtype=np.float64)
    n_u = world.universe.n_bonds
    for i in range(n_single_quotes):
        spec = world.universe.bond_spec(i % n_u)
        t0 = time.perf_counter()
        quote(state, spec, t_query)
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    # Batch 100k throughput
    batch_indices = np.arange(batch_size, dtype=np.int64) % n_u
    # Warm-up small batch
    quote_batch(state, batch_indices[:256], t_query)
    t_b0 = time.perf_counter()
    quote_batch(state, batch_indices, t_query)
    batch_elapsed = max(time.perf_counter() - t_b0, 1e-9)

    return {
        "n_single_quotes": float(n_single_quotes),
        "single_p50_ms": float(np.percentile(latencies_ms, 50)),
        "single_p99_ms": float(np.percentile(latencies_ms, 99)),
        "batch_size": float(batch_size),
        "batch_elapsed_sec": float(batch_elapsed),
        "batch_bonds_per_sec": float(batch_size / batch_elapsed),
    }


def run_sanity_no_nonlinear_check(
    cfg: EngineConfig = _DEFAULT_ENGINE_CFG, seed: int = 100
) -> dict[str, float]:
    """Verify ML residual correction shrinks toward ~0 when G1 nonlinear terms are off."""
    world = generate_g1(
        G1Config(n_bonds=600, n_days=120, seed=seed, include_nonlinear_terms=False)
    )
    res_ml = evaluate_world(
        world=world,
        cfg=cfg,
        ml_refit_every_days=20,
        burn_in_days=30,
        run_baselines=False,
    )
    from dataclasses import replace as dc_replace

    cfg_no_ml = dc_replace(cfg, residual=dc_replace(cfg.residual, enabled=False))
    res_l2 = evaluate_world(
        world=world,
        cfg=cfg_no_ml,
        ml_refit_every_days=20,
        burn_in_days=30,
        run_baselines=False,
    )
    l2_mae = float(res_l2.row_metrics["full_hb_ml__aci"]["overall"]["price_mae_bps"])
    ml_mae = float(res_ml.row_metrics["full_hb_ml__aci"]["overall"]["price_mae_bps"])
    return {
        "mean_abs_delta_bps": float(res_ml.ml_diagnostics["mean_abs_delta_bps"]),
        "clip_rate": float(res_ml.ml_diagnostics["clip_rate"]),
        "fallback_rate": float(res_ml.ml_diagnostics["fallback_rate"]),
        "mae_gain_bps": l2_mae - ml_mae,
    }


def run_benchmark_profile(
    profile_name: str,
    seeds: tuple[int, ...],
    n_bonds: int,
    n_days: int,
    ml_refit_every_days: int,
    burn_in_days: int = 30,
    cfg: EngineConfig = _DEFAULT_ENGINE_CFG,
    g2_generator: Callable[[int, int, int], SyntheticWorld] | None = None,
) -> dict[str, Any]:
    """Execute complete G1 + G2 benchmark suite, shock recovery, sanity flag, and perf test."""
    from src.data.generator_g2 import G2Config, generate_g2

    g1_results: list[SeedEvalResult] = []
    g2_results: list[SeedEvalResult] = []

    for seed in seeds:
        w1 = generate_g1(G1Config(n_bonds=n_bonds, n_days=n_days, seed=seed))
        g1_results.append(
            evaluate_world(
                w1,
                cfg=cfg,
                ml_refit_every_days=ml_refit_every_days,
                burn_in_days=burn_in_days,
                run_baselines=True,
            )
        )
        if g2_generator is not None:
            w2 = g2_generator(n_bonds, n_days, seed)
        else:
            w2 = generate_g2(G2Config(n_bonds=n_bonds, n_days=n_days, seed=seed))
        g2_results.append(
            evaluate_world(
                w2,
                cfg=cfg,
                ml_refit_every_days=ml_refit_every_days,
                burn_in_days=burn_in_days,
                run_baselines=True,
            )
        )

    g1_agg = aggregate_seed_results(g1_results)
    g2_agg = aggregate_seed_results(g2_results)
    shock = run_shock_experiment(
        cfg=cfg,
        seeds=seeds[: min(len(seeds), 3)],
        n_bonds=min(n_bonds, 600),
        n_days=150,
        shock_day=75,
        shock_bps=150.0,
    )
    perf = benchmark_latency_and_throughput(cfg=cfg, seed=seeds[0])
    sanity = run_sanity_no_nonlinear_check(cfg=cfg, seed=seeds[0])

    return {
        "profile": profile_name,
        "seeds": list(seeds),
        "n_bonds": n_bonds,
        "n_days": n_days,
        "ml_refit_every_days": ml_refit_every_days,
        "burn_in_days": burn_in_days,
        "g1": g1_agg,
        "g2": g2_agg,
        "shock": shock,
        "performance": perf,
        "sanity_no_nonlinear": sanity,
    }
