"""Benchmark reporting, rounded output hashing, and JSON run-manifest writer."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from src.config import BUCKET_NAMES, EngineConfig

_DEFAULT_ENGINE_CFG = EngineConfig()

ROW_LABELS: dict[str, str] = {
    "comps_only__naive_band": "L1 Comps + Naive Band",
    "comps_only__static_conformal": "L1 Comps + Static Conformal",
    "comps_only__aci": "L1 Comps + ACI",
    "comps_plus_hierarchy__naive_band": "L1+L2 Hierarchy + Naive Band",
    "comps_plus_hierarchy__static_conformal": "L1+L2 Hierarchy + Static Conformal",
    "comps_plus_hierarchy__aci": "L1+L2 Hierarchy + ACI",
    "full_hb_ml__naive_band": "Full (L1+L2+L2.5 ML) + Naive Band",
    "full_hb_ml__static_conformal": "Full (L1+L2+L2.5 ML) + Static Conformal",
    "full_hb_ml__aci": "Full (L1+L2+L2.5 ML) + ACI",
    "lgbm_cqr": "LightGBM + CQR (equal budget)",
}


def round_nested(obj: Any, decimals: int = 6) -> Any:
    """Recursively round floats to `decimals` places for deterministic hashing."""
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return str(obj)
        return round(obj, decimals)
    if isinstance(obj, (np.floating, np.integer)):
        val = float(obj)
        if not np.isfinite(val):
            return str(val)
        return round(val, decimals)
    if isinstance(obj, dict):
        return {str(k): round_nested(v, decimals) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [round_nested(v, decimals) for v in obj]
    return obj


def compute_output_hash(results: dict[str, Any], decimals: int = 6) -> str:
    """Compute SHA-256 hash over rounded deterministic benchmark outputs (excluding timings)."""
    hashable = {k: v for k, v in results.items() if k != "performance"}
    payload = json.dumps(round_nested(hashable, decimals), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out
    except Exception:
        return "unknown"


def build_run_manifest(
    results: dict[str, Any], cfg: EngineConfig = _DEFAULT_ENGINE_CFG
) -> dict[str, Any]:
    """Create run manifest with SHA, seed, config hash, library versions, and output hash."""
    return {
        "git_sha": _git_sha(),
        "profile": results["profile"],
        "seeds": results["seeds"],
        "config_hash": cfg.config_hash(),
        "output_hash": compute_output_hash(results, decimals=6),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "lightgbm": lgb.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
    }


def _fmt_ci(stat: dict[str, float], scale: float = 1.0, dec: int = 1) -> str:
    m = stat["mean"] * scale
    c = stat["ci95"] * scale
    if not np.isfinite(m):
        return "nan"
    return f"{m:.{dec}f}±{c:.{dec}f}"


def format_markdown_report(
    results: dict[str, Any], manifest: dict[str, Any]
) -> str:
    """Render concise, auditable Markdown report covering G1, G2, buckets, ML, shock, and perf."""
    lines: list[str] = []
    env = manifest["environment"]
    lines.append(f"# FairMark-HB Benchmark Report (`{results['profile']}` profile)")
    lines.append("")
    lines.append(
        f"- **Seeds**: `{results['seeds']}` | **Bonds**: `{results['n_bonds']}` | "
        f"**Days**: `{results['n_days']}` | **Burn-in excluded**: `{results['burn_in_days']}d`"
    )
    lines.append(
        f"- **Environment**: Python `{env['python']}`, NumPy `{env['numpy']}`, "
        f"LightGBM `{env['lightgbm']}`, CPUs `{env['cpu_count']}`"
    )
    lines.append(
        f"- **Manifest**: `config_hash={manifest['config_hash']}`, "
        f"`output_hash={manifest['output_hash'][:16]}...`, `git_sha={manifest['git_sha'][:12]}`"
    )
    lines.append("")

    for gen_key, title in (("g1", "Generator G1 (Misspecified + Known Nonlinearity)"), ("g2", "Generator G2 (Independent Heavy-Tailed)")):
        agg = results[gen_key]
        rows = agg["rows"]
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Method | Cov 80% | Cov 90% | Cov 95% | Oracle Cov 90% | Width 90 (bps) | Price MAE (bps) | Winkler 90 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for rn, label in ROW_LABELS.items():
            ov = rows[rn]["overall"]
            lines.append(
                f"| {label} | "
                f"{_fmt_ci(ov['cov_80'], 100.0, 1)}% | "
                f"{_fmt_ci(ov['cov_90'], 100.0, 1)}% | "
                f"{_fmt_ci(ov['cov_95'], 100.0, 1)}% | "
                f"{_fmt_ci(ov['oracle_cov_90'], 100.0, 1)}% | "
                f"{_fmt_ci(ov['mean_width_90'], 1.0, 1)} | "
                f"{_fmt_ci(ov['price_mae_bps'], 1.0, 1)} | "
                f"{_fmt_ci(ov['winkler_90'], 1.0, 1)} |"
            )
        lines.append("")

        # Per-bucket breakdown for Full engine vs L2 vs CQR
        lines.append(f"### {gen_key.upper()} Per-Bucket Breakdown (90% Nominal)")
        lines.append("")
        lines.append(
            "| Bucket | Size (trades) | Full Cov 90% | Full Width | L2 Price MAE | Full Price MAE | CQR Price MAE | Gain vs L2 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for b in BUCKET_NAMES:
            fb = rows["full_hb_ml__aci"][b]
            l2b = rows["comps_plus_hierarchy__aci"][b]
            cqrb = rows["lgbm_cqr"][b]
            gain = l2b["price_mae_bps"]["mean"] - fb["price_mae_bps"]["mean"]
            note = " (no gain)" if gain <= 0.1 else ""
            lines.append(
                f"| {b} | {fb['n']['mean']:.0f} | "
                f"{_fmt_ci(fb['cov_90'], 100.0, 1)}% | "
                f"{_fmt_ci(fb['mean_width_90'], 1.0, 1)} | "
                f"{_fmt_ci(l2b['price_mae_bps'], 1.0, 1)} | "
                f"{_fmt_ci(fb['price_mae_bps'], 1.0, 1)} | "
                f"{_fmt_ci(cqrb['price_mae_bps'], 1.0, 1)} | "
                f"{gain:+.2f}{note} |"
            )
        lines.append("")

        ml = agg["ml_diagnostics"]
        lines.append(
            f"**{gen_key.upper()} ML Diagnostics**: "
            f"mean `|delta| = {ml['mean_abs_delta_bps'][0]:.2f}` bps, "
            f"clip rate `= {ml['clip_rate'][0] * 100:.2f}%`, "
            f"fallback/OOD rate `= {ml['fallback_rate'][0] * 100:.2f}%`"
        )
        top_imp = sorted(
            ml["feature_importances_mean"].items(), key=lambda kv: kv[1], reverse=True
        )[:5]
        imp_str = ", ".join(f"`{k}`={v:.3f}" for k, v in top_imp)
        lines.append(f"- Top ML gain importances: {imp_str}")
        lines.append("")

    sh = results["shock"]
    lines.append("## Shock Recovery (+150 bps on day 75)")
    lines.append("")
    lines.append(
        f"- **ACI**: recovers within {sh['tolerance_pts']*100:.0f} pts in "
        f"`{sh['aci_trades_to_recover']:.0f}` trades (~`{sh['aci_days_to_recover']:.1f}` days); "
        f"post-shock long-run cov = `{sh['aci_long_run_cov']*100:.1f}±{sh['aci_long_run_ci95']*100:.1f}%`"
    )
    lines.append(
        f"- **Static Conformal**: recovery trades = `{sh['static_trades_to_recover']}`; "
        f"post-shock long-run cov = `{sh['static_long_run_cov']*100:.1f}±{sh['static_long_run_ci95']*100:.1f}%`"
    )
    lines.append("")

    pf = results["performance"]
    lines.append("## Latency & Throughput")
    lines.append("")
    lines.append(
        f"- Single-bond `quote` ({int(pf['n_single_quotes'])} calls): "
        f"`p50 = {pf['single_p50_ms']:.3f} ms`, `p99 = {pf['single_p99_ms']:.3f} ms`"
    )
    lines.append(
        f"- Batch `quote_batch` ({int(pf['batch_size'])} bonds): "
        f"`{pf['batch_bonds_per_sec']:.0f} bonds/sec` (`{pf['batch_elapsed_sec']:.2f} s`)"
    )
    lines.append("")
    sn = results["sanity_no_nonlinear"]
    lines.append(
        f"## Sanity Check (`include_nonlinear_terms=False` on G1): "
        f"mean `|delta| = {sn['mean_abs_delta_bps']:.2f}` bps, "
        f"MAE gain `= {sn.get('mae_gain_bps', 0.0):+.2f}` bps, "
        f"clip rate `= {sn['clip_rate']*100:.2f}%`, fallback `= {sn['fallback_rate']*100:.2f}%`"
    )
    lines.append("")
    return "\n".join(lines)


def write_results_bundle(
    results: dict[str, Any], out_dir: str | Path, cfg: EngineConfig = _DEFAULT_ENGINE_CFG
) -> tuple[Path, Path, Path]:
    """Write `benchmark.json`, `manifest.json`, and `summary.md` to `out_dir`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest = build_run_manifest(results, cfg)
    md = format_markdown_report(results, manifest)

    bench_file = out_path / "benchmark.json"
    manifest_file = out_path / "manifest.json"
    summary_file = out_path / "summary.md"

    bench_file.write_text(json.dumps(round_nested(results, 6), indent=2), encoding="utf-8")
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary_file.write_text(md, encoding="utf-8")
    return bench_file, manifest_file, summary_file
