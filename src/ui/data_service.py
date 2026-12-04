"""Cached simulation and data-shaping layer for the FairMark-HB Streamlit UI.

All prices, spreads, and conformal intervals come strictly from existing engine
functions (`quote`, `quote_batch`, `observe`, `refit_ml`) and baselines
(`StaticConformalTracker`). This module never computes prices or intervals itself.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.baselines import StaticConformalTracker
from src.config import BUCKET_NAMES, RATING_NAMES, SECTOR_NAMES, EngineConfig, PrintGuardConfig
from src.data.generator import G1Config, generate_g1
from src.data.loader import load_csv_world_with_report
from src.data.world import BondUniverse, TradeEvent, TradeTape
from src.engine import BatchQuotes, EngineState, Quote, observe, quote, quote_batch, refit_ml

CONFIDENCE_DISPLAY: dict[str, str] = {
    "HIGH": "● High",
    "MEDIUM": "● Medium",
    "LOW": "● Low",
    "ABSTAIN": "● Abstain",
    "UNCALIBRATED": "● Uncalibrated",
}


@dataclass
class SimulationBundle:
    """Complete cached simulation state and recorded diagnostic tables."""

    seed: int
    shock_bps: float
    shock_day: int
    t_query: float
    universe: BondUniverse
    state: EngineState
    reliability_df: pd.DataFrame
    static_vs_aci_df: pd.DataFrame
    aci_trace_df: pd.DataFrame
    bond_sparklines: dict[int, list[float]]
    book_batch: BatchQuotes
    is_synthetic: bool = True
    load_summary: str = ""


def _replay_market(
    universe: BondUniverse,
    trades: TradeTape,
    cfg: EngineConfig,
    *,
    seed: int = 0,
    shock_bps: float = 0.0,
    shock_day: int = 75,
    burn_in_t: float = 30.0,
    compare_start_t: float = 30.0,
    trace_start_t: float = 40.0,
    t_query: float = 120.0,
    n_days_for_synthetic: int | None = None,
    is_synthetic: bool = True,
    load_summary: str = "",
) -> SimulationBundle:
    """Run causal day/timestamp-batched replay for synthetic or CSV bond markets."""
    state = EngineState(universe, cfg)
    static_tracker = StaticConformalTracker(cfg=cfg.conformal)
    levels = cfg.conformal.levels

    aci_hits: dict[tuple[str, float], list[int]] = {
        (b, lvl): [] for b in BUCKET_NAMES for lvl in levels
    }
    static_hits_90: dict[str, list[int]] = {b: [] for b in BUCKET_NAMES}
    aci_hits_90_post: dict[str, list[int]] = {b: [] for b in BUCKET_NAMES}
    aci_trace_rows: list[dict[str, object]] = []
    sparklines: dict[int, list[float]] = {int(bid): [] for bid in universe.bond_id}

    frozen_static = False
    last_refit_ts = -float("inf")

    if n_days_for_synthetic is not None:
        day_ints = trades.timestamp.astype(np.int64)
        day_boundaries: dict[int, tuple[int, int]] = {}
        if trades.n_trades > 0:
            unique_days, start_idx, counts = np.unique(
                day_ints, return_index=True, return_counts=True
            )
            for d_val, s_i, c_i in zip(unique_days, start_idx, counts, strict=True):
                day_boundaries[int(d_val)] = (int(s_i), int(s_i + c_i))
        steps: list[tuple[float, int, int]] = [
            (float(d), day_boundaries[d][0], day_boundaries[d][1]) if d in day_boundaries else (float(d), 0, 0)
            for d in range(n_days_for_synthetic)
        ]
    else:
        steps = []
        idx = 0
        m = trades.n_trades
        while idx < m:
            ts_val = float(trades.timestamp[idx])
            end = idx + 1
            while end < m and float(trades.timestamp[end]) == ts_val:
                end += 1
            steps.append((ts_val, idx, end))
            idx = end

    scenario_label = f"+{int(shock_bps)} bps" if shock_bps > 0 else "Baseline (0 bps)"

    for step_ts, s_idx, e_idx in steps:
        if not frozen_static and step_ts >= burn_in_t:
            static_tracker.freeze_calibration()
            state.calibrate_tag_thresholds()
            frozen_static = True

        if step_ts - last_refit_ts >= 20.0 and len(state.ml_rows) >= cfg.residual.min_train_rows:
            if refit_ml(state, step_ts):
                last_refit_ts = step_ts

        if step_ts >= trace_start_t:
            for b in BUCKET_NAMES:
                qm = state.conformal.get_radius_multiplier(b, 0.90)
                if math.isfinite(qm):
                    aci_trace_rows.append(
                        {
                            "day": step_ts,
                            "bucket": b,
                            "q_multiplier": float(qm),
                            "scenario": scenario_label,
                        }
                    )

        if e_idx <= s_idx:
            continue

        day_bond_ids = trades.bond_id[s_idx:e_idx]
        day_bond_indices = np.array(
            [state.bond_id_to_idx[int(bid)] for bid in day_bond_ids], dtype=np.int64
        )
        batch_q = quote_batch(state, day_bond_indices, t=step_ts)

        q_mult_today = {
            (b, lvl): state.conformal.get_radius_multiplier(b, lvl)
            for b in BUCKET_NAMES
            for lvl in levels
        }

        for local_i in range(e_idx - s_idx):
            g_i = s_idx + local_i
            b_id = int(day_bond_ids[local_i])
            y_obs = float(trades.spread_bps[g_i])
            bucket = batch_q.buckets[local_i]
            mu_a = float(batch_q.mu_a[local_i])
            sd_p = float(batch_q.sd_p[local_i])
            scale = max(sd_p, cfg.conformal.score_scale_floor)

            bounds_by_lvl: dict[float, tuple[float, float]] = {}
            for lvl in levels:
                qm = q_mult_today[(bucket, lvl)]
                if math.isinf(qm):
                    bounds_by_lvl[lvl] = (-float("inf"), float("inf"))
                else:
                    hw = qm * scale
                    bounds_by_lvl[lvl] = (mu_a - hw, mu_a + hw)

            if step_ts >= burn_in_t:
                for lvl in levels:
                    lo_l, hi_l = bounds_by_lvl[lvl]
                    aci_hits[(bucket, lvl)].append(1 if (lo_l <= y_obs <= hi_l) else 0)

            if step_ts >= compare_start_t:
                lo_s, hi_s = static_tracker.predict_bounds(bucket, mu_a, sd_p, 0.90)
                static_hits_90[bucket].append(1 if (lo_s <= y_obs <= hi_s) else 0)
                lo_a, hi_a = bounds_by_lvl[0.90]
                aci_hits_90_post[bucket].append(1 if (lo_a <= y_obs <= hi_a) else 0)

            issued_proxy = Quote(
                bond_id=b_id,
                t=step_ts,
                bucket=bucket,
                spread_lo=bounds_by_lvl[0.90][0],
                spread_point=mu_a,
                spread_hi=bounds_by_lvl[0.90][1],
                price_lo=0.0,
                price_point=0.0,
                price_hi=0.0,
                bounds_by_level=bounds_by_lvl,
                mu_comps=float(batch_q.mu_comps[local_i]),
                mu_p=float(batch_q.mu_p[local_i]),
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
                    timestamp=step_ts,
                    spread_bps=y_obs,
                ),
                issued_quote=issued_proxy,
                snapshot_features=batch_q.features[local_i],
                record_calibration_sd=(step_ts < burn_in_t),
            )
            static_tracker.observe(bucket, y_obs, mu_a, sd_p)
            hist_list = sparklines[b_id]
            hist_list.append(y_obs)
            if len(hist_list) > 20:
                del hist_list[0]

    rel_rows: list[dict[str, object]] = []
    for b in BUCKET_NAMES:
        for lvl in levels:
            hits = aci_hits[(b, lvl)]
            n_h = len(hits)
            if n_h > 0:
                emp = float(np.mean(hits))
                se = math.sqrt(max(emp * (1.0 - emp), 1e-9) / n_h)
                ci_lo = max(0.0, emp - 1.96 * se)
                ci_hi = min(1.0, emp + 1.96 * se)
            else:
                emp, ci_lo, ci_hi = float("nan"), float("nan"), float("nan")
            rel_rows.append(
                {
                    "bucket": b,
                    "nominal": lvl * 100.0,
                    "empirical": emp * 100.0 if math.isfinite(emp) else float("nan"),
                    "ci_lo": ci_lo * 100.0 if math.isfinite(ci_lo) else float("nan"),
                    "ci_hi": ci_hi * 100.0 if math.isfinite(ci_hi) else float("nan"),
                    "n_samples": n_h,
                }
            )
    reliability_df = pd.DataFrame(rel_rows)

    comp_rows: list[dict[str, object]] = []
    for b in BUCKET_NAMES:
        s_h = static_hits_90[b]
        a_h = aci_hits_90_post[b]
        comp_rows.append(
            {
                "bucket": b,
                "method": "Static Conformal",
                "coverage_pct": float(np.mean(s_h)) * 100.0 if s_h else 0.0,
                "n_samples": len(s_h),
            }
        )
        comp_rows.append(
            {
                "bucket": b,
                "method": "Mondrian ACI",
                "coverage_pct": float(np.mean(a_h)) * 100.0 if a_h else 0.0,
                "n_samples": len(a_h),
            }
        )
    static_vs_aci_df = pd.DataFrame(comp_rows)

    all_indices = np.arange(universe.n_bonds, dtype=np.int64)
    book_batch = quote_batch(state, all_indices, t=t_query)

    return SimulationBundle(
        seed=int(seed),
        shock_bps=float(shock_bps),
        shock_day=shock_day,
        t_query=t_query,
        universe=universe,
        state=state,
        reliability_df=reliability_df,
        static_vs_aci_df=static_vs_aci_df,
        aci_trace_df=pd.DataFrame(aci_trace_rows),
        bond_sparklines=sparklines,
        book_batch=book_batch,
        is_synthetic=is_synthetic,
        load_summary=load_summary,
    )


@st.cache_resource(show_spinner="Running FairMark-HB causal market replay...")
def run_ui_simulation(
    seed: int,
    shock_bps: float = 0.0,
    n_bonds: int = 400,
    n_days: int = 120,
    shock_day: int = 75,
    burn_in_days: int = 30,
    robust_prints: bool = False,
) -> SimulationBundle:
    """Replay synthetic market day-by-day using the production engine."""
    cfg = EngineConfig(print_guard=PrintGuardConfig(enabled=robust_prints))
    eff_shock_day = shock_day if shock_bps > 0.0 else None
    world = generate_g1(
        G1Config(
            n_bonds=n_bonds,
            n_days=n_days,
            seed=int(seed),
            shock_day=eff_shock_day,
            shock_bps=float(shock_bps),
            shock_vol_mult=1.8 if shock_bps > 0.0 else 1.0,
        )
    )
    return _replay_market(
        universe=world.universe,
        trades=world.trades,
        cfg=cfg,
        seed=int(seed),
        shock_bps=float(shock_bps),
        shock_day=shock_day,
        burn_in_t=float(burn_in_days),
        compare_start_t=float(shock_day if shock_bps > 0.0 else burn_in_days),
        trace_start_t=40.0,
        t_query=float(n_days),
        n_days_for_synthetic=n_days,
        is_synthetic=True,
    )


@st.cache_data(show_spinner="Running FairMark-HB on uploaded CSV market...")
def run_ui_csv_simulation(
    bonds_bytes: bytes,
    trades_bytes: bytes,
    *,
    robust_prints: bool = False,
    fallback_unknown_sector: bool = True,
) -> SimulationBundle:
    """Replay out-of-sample uploaded CSV bond and trade files."""
    cfg = EngineConfig(print_guard=PrintGuardConfig(enabled=robust_prints))
    default_sec = "Industrials" if fallback_unknown_sector else None
    with tempfile.TemporaryDirectory() as tmpdir:
        b_path = Path(tmpdir) / "bonds.csv"
        t_path = Path(tmpdir) / "trades.csv"
        b_path.write_bytes(bonds_bytes)
        t_path.write_bytes(trades_bytes)
        universe, trades, report = load_csv_world_with_report(
            b_path,
            t_path,
            day_count=cfg.pricing.default_day_count,
            default_unknown_sector=default_sec,
        )

    if trades.n_trades > 0:
        t_min = float(trades.timestamp[0])
        t_max = float(trades.timestamp[-1])
        span = max(0.0, t_max - t_min)
        burn_in_t = t_min + 0.25 * span
        t_query = t_max + 1.0
    else:
        burn_in_t = 0.0
        t_query = 1.0

    summary = (
        f"Loaded {universe.n_bonds} bonds, {trades.n_trades} trades "
        f"(quarantined rows: {len(report.rejected_rows)}, "
        f"low-evidence bonds: {len(report.low_evidence_bond_ids)})."
    )
    return _replay_market(
        universe=universe,
        trades=trades,
        cfg=cfg,
        burn_in_t=burn_in_t,
        compare_start_t=burn_in_t,
        trace_start_t=burn_in_t,
        t_query=t_query,
        n_days_for_synthetic=None,
        is_synthetic=False,
        load_summary=summary,
    )


def get_single_bond_quote(bundle: SimulationBundle, bond_idx: int) -> Quote:
    """Call pure `engine.quote` for the selected bond at `bundle.t_query`."""
    spec = bundle.universe.bond_spec(bond_idx)
    return quote(bundle.state, spec, bundle.t_query)


def build_comps_dataframe(bundle: SimulationBundle, q: Quote) -> pd.DataFrame:
    """Format comparable bonds of `q` with plain-language columns."""
    u = bundle.universe
    rows: list[dict[str, object]] = []
    for cid, cw in zip(q.comp_bond_ids, q.comp_weights, strict=True):
        c_idx = bundle.state.bond_id_to_idx[int(cid)]
        rows.append(
            {
                "Bond": f"Bond {int(cid)}",
                "Sector": SECTOR_NAMES[int(u.sector[c_idx])],
                "Rating": RATING_NAMES[int(u.rating[c_idx])],
                "Tenor (yrs)": round(float(u.tenor_years[c_idx]), 1),
                "Spread (bps)": round(float(bundle.state.last_trade_spread[c_idx]), 1),
                "Quote Age (days)": round(float(bundle.t_query - bundle.state.last_trade_ts[c_idx]), 1),
                "Weight": float(cw),
            }
        )
    return pd.DataFrame(rows)


def build_book_dataframe(bundle: SimulationBundle) -> pd.DataFrame:
    """Build the full universe book table from `bundle.book_batch`."""
    u = bundle.universe
    st_eng = bundle.state
    batch = bundle.book_batch
    t_q = bundle.t_query

    rows: list[dict[str, object]] = []
    for i in range(u.n_bonds):
        bid = int(u.bond_id[i])
        abstain = bool(batch.abstain[i])
        lo = float(batch.spread_lo[i])
        hi = float(batch.spread_hi[i])
        is_inf = math.isinf(lo) or math.isinf(hi)
        sd_p = float(batch.sd_p[i])

        is_low_ev = u.low_evidence is not None and bool(u.low_evidence[i])

        if abstain:
            tag_key = "ABSTAIN"
        elif is_inf:
            tag_key = "UNCALIBRATED"
        elif is_low_ev:
            tag_key = "LOW"
        elif sd_p <= st_eng.tag_high_sd_bps:
            tag_key = "HIGH"
        elif sd_p <= st_eng.tag_low_sd_bps:
            tag_key = "MEDIUM"
        else:
            tag_key = "LOW"

        last_ts = float(st_eng.last_trade_ts[i])
        age_days = float(t_q - last_ts) if math.isfinite(last_ts) else float("nan")
        width_bps = float(hi - lo) if not is_inf else float("nan")
        ml_status = "Math-only (gate)" if bool(batch.ml_rejected[i]) else "ML applied"
        hist = bundle.bond_sparklines.get(bid, [])

        rows.append(
            {
                "Bond": f"Bond {bid}",
                "Sector": SECTOR_NAMES[int(u.sector[i])],
                "Rating": RATING_NAMES[int(u.rating[i])],
                "Tenor (yrs)": round(float(u.tenor_years[i]), 1),
                "Liquidity": batch.buckets[i].replace("_", " ").title(),
                "Spread (bps)": round(float(batch.spread_point[i]), 1),
                "90% Width (bps)": round(width_bps, 1) if math.isfinite(width_bps) else None,
                "Recent Trades": hist if len(hist) >= 2 else ([hist[0], hist[0]] if len(hist) == 1 else []),
                "Confidence": CONFIDENCE_DISPLAY[tag_key],
                "ConfidenceKey": tag_key,
                "ML Status": ml_status,
                "Quote Age (days)": round(age_days, 1) if math.isfinite(age_days) else None,
            }
        )
    return pd.DataFrame(rows)
