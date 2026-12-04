"""Offline Altair chart builders for FairMark-HB (bundled Vega-Lite, zero CDN)."""

from __future__ import annotations

import math

import altair as alt
import pandas as pd

from src.engine import Quote


def nested_interval_chart(q: Quote) -> alt.Chart | None:
    """Horizontal interval bar with nested 80/90/95% bands and point marker."""
    bands: list[dict[str, object]] = []
    for lvl, thickness, color in (
        (0.95, 22, "#BFDBFE"),
        (0.90, 14, "#60A5FA"),
        (0.80, 7, "#1D4ED8"),
    ):
        lo, hi = q.bounds_by_level.get(lvl, (-float("inf"), float("inf")))
        if math.isfinite(lo) and math.isfinite(hi):
            bands.append(
                {
                    "row": "Spread Interval",
                    "band": f"{int(round(lvl * 100))}% Band",
                    "lo": round(lo, 1),
                    "hi": round(hi, 1),
                    "width": round(hi - lo, 1),
                    "point": round(q.spread_point, 1),
                    "thickness": thickness,
                    "color": color,
                }
            )
    if not bands:
        return None

    df = pd.DataFrame(bands)
    x_min = min(float(df["lo"].min()), q.spread_point)
    x_max = max(float(df["hi"].max()), q.spread_point)
    pad = max(5.0, 0.12 * (x_max - x_min))
    x_scale = alt.Scale(domain=[x_min - pad, x_max + pad])

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X("lo:Q", scale=x_scale, title="Credit Spread (bps)"),
            x2="hi:Q",
            y=alt.Y("row:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
            size=alt.Size("thickness:Q", legend=None, scale=None),
            color=alt.Color(
                "band:N",
                scale=alt.Scale(
                    domain=["95% Band", "90% Band", "80% Band"],
                    range=["#BFDBFE", "#60A5FA", "#1D4ED8"],
                ),
                legend=alt.Legend(orient="bottom", direction="horizontal", title=None),
            ),
            tooltip=[
                alt.Tooltip("band:N", title="Confidence Level"),
                alt.Tooltip("lo:Q", title="Lower (bps)", format=".1f"),
                alt.Tooltip("point:Q", title="Point (bps)", format=".1f"),
                alt.Tooltip("hi:Q", title="Upper (bps)", format=".1f"),
                alt.Tooltip("width:Q", title="Width (bps)", format=".1f"),
            ],
        )
    )

    pt_df = pd.DataFrame(
        [
            {
                "row": "Spread Interval",
                "point": round(q.spread_point, 1),
                "label": f"Point: {q.spread_point:.1f} bps",
            }
        ]
    )
    point = (
        alt.Chart(pt_df)
        .mark_point(shape="diamond", size=140, filled=True, color="#0F172A", stroke="#FFFFFF", strokeWidth=1.5)
        .encode(
            x=alt.X("point:Q", scale=x_scale),
            y=alt.Y("row:N"),
            tooltip=[alt.Tooltip("point:Q", title="Point Spread (bps)", format=".1f")],
        )
    )
    point_label = (
        alt.Chart(pt_df)
        .mark_text(dy=-22, fontSize=11, fontWeight="bold", color="#0F172A")
        .encode(
            x=alt.X("point:Q", scale=x_scale),
            y=alt.Y("row:N"),
            text="label:N",
        )
    )

    return (
        (bars + point + point_label)
        .properties(height=125)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0", gridOpacity=0.6)
    )


def stress_ghost_interval_chart(
    q_base: Quote, q_shock: Quote, shock_bps: float
) -> alt.Chart | None:
    """Compare pre-shock (faint ghost) vs shocked 90% spread interval."""
    rows: list[dict[str, object]] = []
    for label, q_obj, color, opacity in (
        ("Pre-shock (0 bps)", q_base, "#94A3B8", 0.38),
        (f"Shocked (+{int(shock_bps)} bps)", q_shock, "#2563EB", 0.90),
    ):
        lo, hi = q_obj.bounds_by_level.get(0.90, (-float("inf"), float("inf")))
        if math.isfinite(lo) and math.isfinite(hi):
            rows.append(
                {
                    "scenario": label,
                    "lo": round(lo, 1),
                    "hi": round(hi, 1),
                    "point": round(q_obj.spread_point, 1),
                    "width": round(hi - lo, 1),
                    "color": color,
                    "opacity": opacity,
                }
            )
    if not rows:
        return None

    df = pd.DataFrame(rows)
    x_min = min(float(df["lo"].min()), q_base.spread_point, q_shock.spread_point)
    x_max = max(float(df["hi"].max()), q_base.spread_point, q_shock.spread_point)
    pad = max(8.0, 0.10 * (x_max - x_min))
    x_scale = alt.Scale(domain=[x_min - pad, x_max + pad])

    bars = (
        alt.Chart(df)
        .mark_bar(size=18, cornerRadius=4)
        .encode(
            x=alt.X("lo:Q", scale=x_scale, title="90% Spread Interval (bps)"),
            x2="hi:Q",
            y=alt.Y(
                "scenario:N",
                title=None,
                sort=["Pre-shock (0 bps)", f"Shocked (+{int(shock_bps)} bps)"],
                axis=alt.Axis(labelLimit=220),
            ),
            color=alt.Color("color:N", scale=None),
            opacity=alt.Opacity("opacity:Q", legend=None, scale=None),
            tooltip=[
                alt.Tooltip("scenario:N", title="Scenario"),
                alt.Tooltip("lo:Q", title="Lower (bps)", format=".1f"),
                alt.Tooltip("point:Q", title="Point (bps)", format=".1f"),
                alt.Tooltip("hi:Q", title="Upper (bps)", format=".1f"),
                alt.Tooltip("width:Q", title="Width (bps)", format=".1f"),
            ],
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(shape="diamond", size=120, filled=True, color="#0F172A", stroke="#FFFFFF", strokeWidth=1.2)
        .encode(
            x=alt.X("point:Q", scale=x_scale),
            y=alt.Y("scenario:N", sort=["Pre-shock (0 bps)", f"Shocked (+{int(shock_bps)} bps)"]),
            tooltip=[
                alt.Tooltip("scenario:N", title="Scenario"),
                alt.Tooltip("point:Q", title="Point (bps)", format=".1f"),
            ],
        )
    )
    return (
        (bars + pts)
        .properties(height=125)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0", gridOpacity=0.6)
    )


def aci_rewidening_chart(
    trace_base: pd.DataFrame, trace_shock: pd.DataFrame, shock_day: int, selected_bucket: str
) -> alt.Chart | None:
    """Line chart of ACI 90% quantile multiplier over time showing shock re-widening."""
    combined = pd.concat([trace_base, trace_shock], ignore_index=True)
    if combined.empty:
        return None
    sub = combined[combined["bucket"] == selected_bucket].copy()
    if sub.empty:
        return None

    lines = (
        alt.Chart(sub)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("day:Q", title="Simulation Day"),
            y=alt.Y("q_multiplier:Q", title="ACI 90% Multiplier (q_t)", scale=alt.Scale(zero=False)),
            color=alt.Color("scenario:N", title="Scenario"),
            strokeDash=alt.StrokeDash(
                "scenario:N",
                scale=alt.Scale(
                    domain=sorted(sub["scenario"].unique().tolist()),
                    range=[[4, 3], [1, 0]] if len(sub["scenario"].unique()) > 1 else [[1, 0]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("day:Q", title="Day"),
                alt.Tooltip("scenario:N", title="Scenario"),
                alt.Tooltip("q_multiplier:Q", title="ACI q_t", format=".2f"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame([{"day": shock_day}]))
        .mark_rule(color="#D97706", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="day:Q")
    )
    return (
        (lines + rule)
        .properties(height=230)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0", gridOpacity=0.6)
    )


def reliability_diagram_chart(rel_df: pd.DataFrame) -> alt.Chart | None:
    """Nominal vs empirical coverage reliability diagram with diagonal and 95% CI bands."""
    clean = rel_df.dropna(subset=["empirical"]).copy()
    if clean.empty:
        return None
    clean["bucket_label"] = clean["bucket"].str.replace("_", " ").str.title()

    diag_df = pd.DataFrame([{"nominal": 75.0, "empirical": 75.0}, {"nominal": 98.0, "empirical": 98.0}])
    diag = (
        alt.Chart(diag_df)
        .mark_line(color="#64748B", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(x="nominal:Q", y="empirical:Q")
    )

    bands = (
        alt.Chart(clean)
        .mark_area(opacity=0.14)
        .encode(
            x=alt.X("nominal:Q", scale=alt.Scale(domain=[75, 98]), title="Nominal Target (%)"),
            y=alt.Y("ci_lo:Q", scale=alt.Scale(domain=[72, 100]), title="Empirical Coverage (%)"),
            y2="ci_hi:Q",
            color=alt.Color(
                "bucket_label:N",
                title=None,
                legend=alt.Legend(orient="bottom", direction="horizontal"),
            ),
        )
    )
    lines = (
        alt.Chart(clean)
        .mark_line(point=alt.OverlayMarkDef(size=65, filled=True), strokeWidth=2.5)
        .encode(
            x=alt.X("nominal:Q", scale=alt.Scale(domain=[75, 98])),
            y=alt.Y("empirical:Q", scale=alt.Scale(domain=[72, 100])),
            color=alt.Color(
                "bucket_label:N",
                title=None,
                legend=alt.Legend(orient="bottom", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("bucket_label:N", title="Bucket"),
                alt.Tooltip("nominal:Q", title="Target (%)", format=".0f"),
                alt.Tooltip("empirical:Q", title="Empirical (%)", format=".1f"),
                alt.Tooltip("ci_lo:Q", title="95% CI Lo", format=".1f"),
                alt.Tooltip("ci_hi:Q", title="95% CI Hi", format=".1f"),
                alt.Tooltip("n_samples:Q", title="Trades"),
            ],
        )
    )
    return (
        (diag + bands + lines)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0", gridOpacity=0.6)
    )


def static_vs_aci_chart(comp_df: pd.DataFrame) -> alt.Chart | None:
    """Side-by-side 90% coverage bar chart comparing Static Conformal vs Mondrian ACI."""
    if comp_df.empty:
        return None
    df = comp_df.copy()
    df["bucket_label"] = df["bucket"].str.replace("_", " ").str.title()

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("bucket_label:N", title=None, sort=["Liquid", "Semi Liquid", "Illiquid"]),
            xOffset="method:N",
            y=alt.Y("coverage_pct:Q", title="90% Empirical Coverage (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "method:N",
                title=None,
                legend=alt.Legend(orient="bottom", direction="horizontal"),
                scale=alt.Scale(
                    domain=["Static Conformal", "Mondrian ACI"],
                    range=["#94A3B8", "#2563EB"],
                ),
            ),
            tooltip=[
                alt.Tooltip("bucket_label:N", title="Bucket"),
                alt.Tooltip("method:N", title="Method"),
                alt.Tooltip("coverage_pct:Q", title="Coverage (%)", format=".1f"),
                alt.Tooltip("n_samples:Q", title="Trades"),
            ],
        )
    )
    target = (
        alt.Chart(pd.DataFrame([{"y": 90.0}]))
        .mark_rule(color="#0F172A", strokeDash=[4, 4], strokeWidth=1.5)
        .encode(y="y:Q")
    )
    return (
        (bars + target)
        .properties(height=280)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#E2E8F0", gridOpacity=0.6)
    )
