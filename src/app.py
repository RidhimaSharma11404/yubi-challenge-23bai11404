"""FairMark-HB Modern Fintech Dashboard (UI-only layer).

Displays outputs strictly from the existing FairMark-HB engine without
recomputing prices or intervals. Uses offline Streamlit + bundled Altair.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.config import BUCKET_NAMES, RATING_NAMES, SECTOR_NAMES
from src.engine import Quote
from src.ui.charts import (
    aci_rewidening_chart,
    nested_interval_chart,
    reliability_diagram_chart,
    static_vs_aci_chart,
    stress_ghost_interval_chart,
)
from src.ui.data_service import (
    CONFIDENCE_DISPLAY,
    SimulationBundle,
    build_book_dataframe,
    build_comps_dataframe,
    get_single_bond_quote,
    run_ui_csv_simulation,
    run_ui_simulation,
)

_INTERVAL_HELP = (
    "Intervals are calibrated with adaptive conformal inference per liquidity bucket, "
    "so they are wider than ±SD. The posterior SD alone under-covers; the conformal "
    "multiplier corrects it to the nominal coverage."
)


def _fmt_price_interval(q: Quote) -> str:
    if q.is_infinite_interval or not (math.isfinite(q.price_lo) and math.isfinite(q.price_hi)):
        return "Uncalibrated"
    return f"{q.price_lo:.2f}–{q.price_hi:.2f}"


def _fmt_spread_interval(q: Quote) -> str:
    if q.is_infinite_interval or not (math.isfinite(q.spread_lo) and math.isfinite(q.spread_hi)):
        return "Not yet calibrated"
    return f"[{q.spread_lo:.1f}, {q.spread_hi:.1f}] bps"


def _render_valuation_tab(bundle: SimulationBundle, selected_idx: int) -> None:
    q = get_single_bond_quote(bundle, selected_idx)
    u = bundle.universe
    bond_header = (
        f"**Bond {q.bond_id}** · {SECTOR_NAMES[int(u.sector[selected_idx])]} · "
        f"{RATING_NAMES[int(u.rating[selected_idx])]} · {u.tenor_years[selected_idx]:.1f} yrs · "
        f"{u.coupon_pct[selected_idx]:.2f}% coupon · "
        f"Bucket: `{q.bucket.replace('_', ' ').title()}`"
    )
    st.caption(bond_header)

    if q.abstain:
        st.warning(
            "● **Abstain**: Neither comparable bonds nor a recent own-trade anchor are available; "
            "the point mark falls back to the hierarchical prior."
        )
    if q.is_infinite_interval:
        st.info(
            "● **Uncalibrated Interval**: Fewer than 20 calibration scores in this bucket "
            "(or `alpha_t <= 0`), so interval bounds are not yet finite."
        )

    # Top row of bordered KPI metric cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Fair Price ($100 face)",
        value=f"{q.price_point:.2f}",
        delta=f"{q.spread_point:.1f} bps spread",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="Deterministic present value per $100 par computed by the pricing engine from final spread.",
    )
    c2.metric(
        label="90% Price Interval",
        value=_fmt_price_interval(q),
        delta=_fmt_spread_interval(q),
        delta_color="off",
        delta_arrow="off",
        border=True,
        help=_INTERVAL_HELP,
    )
    conf_label = CONFIDENCE_DISPLAY.get(q.confidence_tag, q.confidence_tag)
    neff_text = f"n_eff = {q.n_eff:.2f}" if q.n_eff > 0 else "No active comps"
    c3.metric(
        label="Confidence Tag",
        value=conf_label,
        delta=neff_text,
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="n_eff (effective sample size) measures how many fresh, close comparable bonds support the quote.",
    )
    ml_value = "ML applied" if not q.ml_rejected else "Math-only (gate)"
    ml_delta = (
        f"✓ {q.delta:+.1f} bps"
        if not q.ml_rejected
        else f"■ Gate: {q.ml_reject_reason or 'rejected'}"
    )
    c4.metric(
        label="Residual Layer (L2.5)",
        value=ml_value,
        delta=ml_delta,
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="Walk-forward LightGBM residual adjustment with OOD gate, clipping, and exact L2 fallback.",
    )

    # Nested 80/90/95% horizontal interval bar
    with st.container(border=True):
        st.subheader("Spread Uncertainty Bands (80% / 90% / 95%)", help=_INTERVAL_HELP)
        chart = nested_interval_chart(q)
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        else:
            st.info("Interval bands are unavailable until at least 20 calibration scores accumulate in this bucket.")

        band_rows = []
        for lvl in (0.80, 0.90, 0.95):
            lo, hi = q.bounds_by_level.get(lvl, (-float("inf"), float("inf")))
            is_fin = math.isfinite(lo) and math.isfinite(hi)
            band_rows.append(
                {
                    "Nominal Level": f"{int(round(lvl * 100))}%",
                    "Lower Spread (bps)": f"{lo:.1f}" if is_fin else "Uncalibrated",
                    "Point Spread (bps)": f"{q.spread_point:.1f}" if math.isfinite(q.spread_point) else "n/a",
                    "Upper Spread (bps)": f"{hi:.1f}" if is_fin else "Uncalibrated",
                    "Width (bps)": f"{(hi - lo):.1f}" if is_fin else "Uncalibrated",
                }
            )
        st.dataframe(pd.DataFrame(band_rows), width="stretch", hide_index=True)

        lo90, hi90 = q.bounds_by_level.get(0.90, (-float("inf"), float("inf")))
        if math.isfinite(lo90) and math.isfinite(hi90) and math.isfinite(q.sd_p) and q.sd_p > 0.0:
            eff_mult = (0.5 * (hi90 - lo90)) / q.sd_p
            st.caption(
                f"90% half-width = {eff_mult:.1f} x posterior SD (Gaussian would be 1.64 x)"
            )
        else:
            st.caption("90% half-width = n/a (interval not yet calibrated)")

    # Exposed layer summary (waterfall omitted because Quote does not expose prior_mean or fusion weights)
    with st.container(border=True):
        st.subheader("Engine Layer Readouts")
        l1, l2, l3, l4 = st.columns(4)
        l1.metric(
            "L1 Comps Mean",
            f"{q.mu_comps:.1f} bps" if math.isfinite(q.mu_comps) else "n/a",
            delta_arrow="off",
            help="Freshness- and distance-weighted average spread of top-k comparable bonds.",
        )
        l2.metric(
            "Own Last Trade",
            f"{q.own_trade_spread:.1f} bps" if q.own_trade_spread is not None else "None",
            delta=(
                f"{q.own_trade_age_days:.0f} days old"
                if q.own_trade_age_days is not None
                else "No prior print"
            ),
            delta_color="off",
            delta_arrow="off",
        )
        l3.metric(
            "L2 Bayesian Posterior",
            f"{q.mu_p:.1f} bps",
            delta=f"± {q.sd_p:.1f} bps SD",
            delta_color="off",
            delta_arrow="off",
        )
        l4.metric(
            "Final Spread (L2 + ML)",
            f"{q.mu_a:.1f} bps",
            delta=f"ML Δ {q.delta:+.1f} bps" + (" (clipped)" if q.ml_clipped else ""),
            delta_color="off",
            delta_arrow="off",
        )

    # Comparable bonds: top 3 cards + expander dataframe
    with st.container(border=True):
        st.subheader("Comparable Bonds Provenance")
        comps_df = build_comps_dataframe(bundle, q)
        if comps_df.empty:
            st.info("No eligible comparable bonds traded within the lookback window.")
            return

        top3 = comps_df.iloc[:3]
        cols = st.columns(len(top3))
        for col, (_, row) in zip(cols, top3.iterrows(), strict=True):
            with col, st.container(border=True):
                st.markdown(f"**{row['Bond']}** · {row['Rating']} · {row['Sector']}")
                st.metric(
                    label="Last Spread",
                    value=f"{float(row['Spread (bps)']):.1f} bps",
                    delta=f"{float(row['Quote Age (days)']):.0f}d ago · {float(row['Tenor (yrs)']):.1f}y",
                    delta_color="off",
                    delta_arrow="off",
                )
                w_val = float(row["Weight"])
                st.progress(min(1.0, max(0.0, w_val)), text=f"Weight: {w_val * 100:.1f}%")

        rest = comps_df.iloc[3:]
        if not rest.empty:
            with st.expander(f"Remaining {len(rest)} Comparable Bonds", expanded=False):
                st.dataframe(
                    rest,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Bond": st.column_config.TextColumn("Bond"),
                        "Sector": st.column_config.TextColumn("Sector"),
                        "Rating": st.column_config.TextColumn("Rating"),
                        "Tenor (yrs)": st.column_config.NumberColumn("Tenor", format="%.1f yrs"),
                        "Spread (bps)": st.column_config.NumberColumn("Spread", format="%.1f bps"),
                        "Quote Age (days)": st.column_config.NumberColumn("Quote Age", format="%.0f d"),
                        "Weight": st.column_config.ProgressColumn(
                            "Weight", min_value=0.0, max_value=1.0, format="%.3f"
                        ),
                    },
                )


@st.fragment
def _render_stress_fragment(base_bundle: SimulationBundle, selected_idx: int) -> None:
    if not base_bundle.is_synthetic:
        st.info(
            "Day-75 shock replay uses the synthetic G1 market generator. "
            "Switch to **Synthetic Market (G1)** in the sidebar to run interactive shock stress tests."
        )
        return

    with st.container(border=True):
        ctrl_col, info_col = st.columns([2, 3])
        with ctrl_col:
            shock_bps = st.slider(
                "Market Spread Shock on Day 75 (bps)",
                min_value=0,
                max_value=300,
                value=125,
                step=25,
                help="Injects an immediate parallel spread shock + 1.8x volatility regime shift on Day 75.",
            )
        with info_col:
            st.caption(
                "Compare the pre-shock ghost interval (0 bps) against the stressed interval "
                "for the selected bond, and inspect how Mondrian ACI re-widens after the shock."
            )

        shock_bundle = (
            base_bundle
            if shock_bps == 0
            else run_ui_simulation(
                seed=base_bundle.seed,
                shock_bps=float(shock_bps),
                robust_prints=base_bundle.state.cfg.print_guard.enabled,
            )
        )
        q_base = get_single_bond_quote(base_bundle, selected_idx)
        q_shock = get_single_bond_quote(shock_bundle, selected_idx)

        m1, m2, m3 = st.columns(3)
        base_w = (
            q_base.spread_hi - q_base.spread_lo
            if not q_base.is_infinite_interval
            else float("nan")
        )
        shock_w = (
            q_shock.spread_hi - q_shock.spread_lo
            if not q_shock.is_infinite_interval
            else float("nan")
        )
        m1.metric(
            "Pre-shock Fair Price",
            f"{q_base.price_point:.2f}",
            f"{q_base.spread_point:.1f} bps",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        m2.metric(
            f"Shocked Price (+{shock_bps} bps)",
            f"{q_shock.price_point:.2f}",
            f"{q_shock.spread_point - q_base.spread_point:+.1f} bps shift",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        w_delta = f"{shock_w - base_w:+.1f} bps width" if (math.isfinite(base_w) and math.isfinite(shock_w)) else "n/a"
        m3.metric(
            "Shocked 90% Width",
            f"{shock_w:.1f} bps" if math.isfinite(shock_w) else "Uncalibrated",
            w_delta,
            delta_color="off",
            delta_arrow="off",
            border=True,
        )

        ghost_chart = stress_ghost_interval_chart(q_base, q_shock, float(shock_bps))
        if ghost_chart is not None:
            st.altair_chart(ghost_chart, width="stretch")
        else:
            st.info("Pre-shock or shocked interval is currently uncalibrated (infinite).")

    with st.container(border=True):
        st.subheader("ACI Interval Re-Widening Over Time")
        bucket_sel = q_base.bucket
        rewide_chart = aci_rewidening_chart(
            base_bundle.aci_trace_df,
            shock_bundle.aci_trace_df if shock_bps > 0 else pd.DataFrame(),
            shock_day=base_bundle.shock_day,
            selected_bucket=bucket_sel,
        )
        if rewide_chart is not None:
            st.caption(
                f"Showing 90% ACI quantile multiplier (`q_t`) for the **`{bucket_sel.replace('_', ' ').title()}`** "
                "bucket (dashed amber line marks Day 75 shock)."
            )
            st.altair_chart(rewide_chart, width="stretch")
        else:
            st.info("Insufficient post-burn-in scores to plot ACI multiplier trajectory.")


def _render_calibration_tab(base_bundle: SimulationBundle) -> None:
    c_left, c_right = st.columns(2)
    with c_left, st.container(border=True):
        st.subheader("Reliability Diagram (80% / 90% / 95%)")
        st.caption(
            "Empirical vs. nominal target coverage with 95% confidence bands across liquidity buckets."
        )
        rel_chart = reliability_diagram_chart(base_bundle.reliability_df)
        if rel_chart is not None:
            st.altair_chart(rel_chart, width="stretch")
        else:
            st.info("No post-burn-in calibration samples recorded yet.")

    with c_right, st.container(border=True):
        st.subheader("Static Conformal vs. Mondrian ACI (90%)")
        st.caption("Post-burn-in empirical coverage by liquidity bucket against the 90% target line.")
        comp_chart = static_vs_aci_chart(base_bundle.static_vs_aci_df)
        if comp_chart is not None:
            st.altair_chart(comp_chart, width="stretch")
        else:
            st.info("No comparison data available.")

    with st.container(border=True):
        st.subheader("Per-Bucket Calibration & Drift Alarms")
        rel_90 = base_bundle.reliability_df[base_bundle.reliability_df["nominal"] == 90.0].set_index("bucket")
        rows = []
        for b in BUCKET_NAMES:
            b_state = base_bundle.state.conformal.buckets[b]
            l_state = b_state.levels[0.90]
            q_mult = base_bundle.state.conformal.get_radius_multiplier(b, 0.90)
            roll_cov = l_state.rolling_coverage
            drift = roll_cov is not None and abs(roll_cov - 0.90) > 0.05
            emp_90 = float(rel_90.loc[b, "empirical"]) if b in rel_90.index else float("nan")
            n_samp = int(rel_90.loc[b, "n_samples"]) if b in rel_90.index else 0
            rows.append(
                {
                    "Liquidity Bucket": b.replace("_", " ").title(),
                    "Eval Samples": n_samp,
                    "Buffer Scores": len(b_state.scores),
                    "Empirical 90%": round(emp_90, 1) if math.isfinite(emp_90) else None,
                    "Rolling 100 Cov": round(roll_cov * 100.0, 1) if roll_cov is not None else None,
                    "ACI alpha_t": round(l_state.alpha_t, 4),
                    "Multiplier (q_t)": round(q_mult, 2) if math.isfinite(q_mult) else None,
                    "Drift Status": "● Alert (>5 pt drift)" if drift else "● Healthy",
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Empirical 90%": st.column_config.NumberColumn("Empirical 90%", format="%.1f%%"),
                "Rolling 100 Cov": st.column_config.NumberColumn("Rolling 100 Cov", format="%.1f%%"),
                "ACI alpha_t": st.column_config.NumberColumn("ACI alpha_t", format="%.4f"),
                "Multiplier (q_t)": st.column_config.NumberColumn("Multiplier (q_t)", format="%.2f"),
            },
        )


def _render_book_tab(base_bundle: SimulationBundle) -> None:
    book_df = build_book_dataframe(base_bundle)
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.6, 1.4])
        with f1:
            low_abstain_only = st.checkbox("Low or Abstain only", value=False)
        with f2:
            stale_only = st.checkbox("Stale quote (> 5 days)", value=False)
        with f3:
            bucket_filter = st.multiselect(
                "Liquidity Buckets",
                options=["Liquid", "Semi Liquid", "Illiquid"],
                default=["Liquid", "Semi Liquid", "Illiquid"],
            )
        with f4:
            search_txt = st.text_input("Search Bond", placeholder="e.g. Bond 42")

    filtered = book_df.copy()
    if bucket_filter:
        filtered = filtered[filtered["Liquidity"].isin(bucket_filter)]
    if low_abstain_only:
        filtered = filtered[filtered["ConfidenceKey"].isin(["LOW", "ABSTAIN", "UNCALIBRATED"])]
    if stale_only:
        filtered = filtered[filtered["Quote Age (days)"].fillna(999.0) > 5.0]
    if search_txt.strip():
        filtered = filtered[
            filtered["Bond"].str.contains(search_txt.strip(), case=False, na=False)
        ]

    with st.container(border=True):
        st.caption(f"Showing **{len(filtered)}** of **{len(book_df)}** bonds from `quote_batch`.")
        if filtered.empty:
            st.info("No bonds match the active filters.")
            return

        display_cols = [
            "Bond",
            "Sector",
            "Rating",
            "Tenor (yrs)",
            "Liquidity",
            "Spread (bps)",
            "90% Width (bps)",
            "Recent Trades",
            "Confidence",
            "ML Status",
            "Quote Age (days)",
        ]
        st.dataframe(
            filtered[display_cols],
            width="stretch",
            height=460,
            hide_index=True,
            column_config={
                "Bond": st.column_config.TextColumn("Bond", width="small"),
                "Sector": st.column_config.TextColumn("Sector", width="small"),
                "Rating": st.column_config.TextColumn("Rating", width="small"),
                "Tenor (yrs)": st.column_config.NumberColumn("Tenor", format="%.1f y", width="small"),
                "Liquidity": st.column_config.TextColumn("Bucket", width="small"),
                "Spread (bps)": st.column_config.NumberColumn("Spread", format="%.1f bps", width="small"),
                "90% Width (bps)": st.column_config.NumberColumn("90% Width", format="%.1f bps", width="small"),
                "Recent Trades": st.column_config.LineChartColumn(
                    "Trend", width="small", help="Trailing observed trade spreads (bps)"
                ),
                "Confidence": st.column_config.TextColumn("Confidence", width="small"),
                "ML Status": st.column_config.TextColumn("ML Gate", width="medium"),
                "Quote Age (days)": st.column_config.NumberColumn("Age", format="%.0f d", width="small"),
            },
        )


def main() -> None:
    st.set_page_config(
        page_title="FairMark-HB · Illiquid Bond Valuation",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    with st.sidebar:
        st.header("FairMark-HB Engine")
        st.caption(
            "• L1 Comparable Bonds\n"
            "• L2 Hierarchical Bayes\n"
            "• L2.5 Walk-Forward LightGBM\n"
            "• L3 Mondrian ACI"
        )

    st.title("FairMark-HB · Illiquid Bond Valuation")

    with st.container(border=True):
        c_src, c_opt1, c_opt2 = st.columns([2.2, 1.4, 1.4])
        with c_src:
            source_mode = st.radio(
                "Market Data Source",
                options=["Synthetic Market (G1)", "Upload Out-of-Sample CSV"],
                horizontal=True,
                index=0,
            )
        seed = 100
        fallback_sector = True
        with c_opt1:
            if source_mode == "Synthetic Market (G1)":
                seed = int(
                    st.number_input(
                        "Simulation Seed",
                        min_value=0,
                        max_value=999,
                        value=100,
                        step=1,
                        help="Deterministic PCG64 seed controlling synthetic universe and trade arrivals.",
                    )
                )
            else:
                fallback_sector = st.checkbox(
                    "Map unknown sectors to fallback",
                    value=True,
                    help="Maps unseen sector names to Industrials (flagged low_evidence) instead of dropping rows.",
                )
        with c_opt2:
            st.markdown("<div style='height: 1.6rem'></div>", unsafe_allow_html=True)
            robust_prints = st.checkbox(
                "Adversarial Print Guard",
                value=False,
                help="Quarantines extreme isolated outlier prints before updating bond and peer state.",
            )

        bonds_upload = None
        trades_upload = None
        if source_mode == "Upload Out-of-Sample CSV":
            u1, u2 = st.columns(2)
            with u1:
                bonds_upload = st.file_uploader("Upload bonds.csv", type=["csv"])
            with u2:
                trades_upload = st.file_uploader("Upload trades.csv", type=["csv"])

    if source_mode == "Upload Out-of-Sample CSV":
        if bonds_upload is None or trades_upload is None:
            st.info(
                "Upload both **`bonds.csv`** (`bond_id, issuer_id, sector, rating, tenor_years, coupon_pct`) "
                "and **`trades.csv`** (`bond_id, timestamp, spread_bps`) above to inspect out-of-sample data."
            )
            return
        try:
            bundle = run_ui_csv_simulation(
                bonds_bytes=bonds_upload.getvalue(),
                trades_bytes=trades_upload.getvalue(),
                robust_prints=robust_prints,
                fallback_unknown_sector=fallback_sector,
            )
        except Exception as exc:
            st.error(f"Could not load uploaded CSV market: {exc}")
            return
        st.caption(bundle.load_summary)
    else:
        bundle = run_ui_simulation(seed=seed, shock_bps=0.0, robust_prints=robust_prints)

    if robust_prints and bundle.state.quarantined_prints > 0:
        st.caption(f"Adversarial Print Guard quarantined {bundle.state.quarantined_prints} extreme print(s).")

    u = bundle.universe

    bond_labels = [
        f"Bond {int(u.bond_id[i])} · {SECTOR_NAMES[int(u.sector[i])]} · "
        f"{RATING_NAMES[int(u.rating[i])]} · {u.tenor_years[i]:.1f}y"
        for i in range(u.n_bonds)
    ]
    selected_idx = st.selectbox(
        "Select Target Bond",
        options=range(u.n_bonds),
        format_func=lambda i: bond_labels[i],
    )

    tab_val, tab_stress, tab_cal, tab_book = st.tabs(
        ["Valuation", "Stress", "Calibration", "Book"]
    )

    with tab_val:
        _render_valuation_tab(bundle, selected_idx)
    with tab_stress:
        _render_stress_fragment(bundle, selected_idx)
    with tab_cal:
        _render_calibration_tab(bundle)
    with tab_book:
        _render_book_tab(bundle)


if __name__ == "__main__":
    main()
