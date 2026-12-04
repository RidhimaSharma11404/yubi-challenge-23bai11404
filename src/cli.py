"""Command-line interface for FairMark-HB benchmarks and unseen-data CSV quoting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import FULL_PROFILE, RUN_PROFILE, EngineConfig, PrintGuardConfig
from src.data.loader import load_csv_world_with_report
from src.data.world import TradeEvent
from src.engine import EngineState, build_snapshot_for_quote, observe, quote, refit_ml
from src.evaluate import run_benchmark_profile
from src.report import build_run_manifest, format_markdown_report, write_results_bundle

_DEFAULT_ENGINE_CFG = EngineConfig()


def run_csv_pipeline(
    bonds_csv: Path,
    trades_csv: Path,
    out_csv: Path,
    refit_every_days: int = 20,
    as_of: float | None = None,
    default_unknown_sector: str | None = None,
    cfg: EngineConfig = _DEFAULT_ENGINE_CFG,
) -> Path:
    """Replay trades chronologically and emit auditable quotes to `out_csv`."""
    universe, trades, load_report = load_csv_world_with_report(
        bonds_csv,
        trades_csv,
        day_count=cfg.pricing.default_day_count,
        default_unknown_sector=default_unknown_sector,
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not load_report.rejected_rows.empty:
        rej_path = out_csv.parent / "rejected_rows.csv"
        load_report.rejected_rows.to_csv(rej_path, index=False)
        print(
            f"WARNING: Quarantined {len(load_report.rejected_rows)} invalid row(s) -> {rej_path}",
            file=sys.stderr,
        )
    if load_report.low_evidence_bond_ids:
        print(
            f"WARNING: {len(load_report.low_evidence_bond_ids)} bond(s) mapped from NR/unknown "
            "rating or sector to default (flagged low_evidence)",
            file=sys.stderr,
        )

    state = EngineState(universe, cfg)

    if as_of is not None:
        from src.data.world import TradeTape

        mask = trades.timestamp < float(as_of)
        trades = TradeTape(
            event_seq=trades.event_seq[mask],
            bond_id=trades.bond_id[mask],
            timestamp=trades.timestamp[mask],
            spread_bps=trades.spread_bps[mask],
        )

    records: list[dict[str, object]] = []
    last_refit = -float("inf")

    # Group strictly by ascending timestamp so same-timestamp trades never leak into each other
    idx = 0
    m = trades.n_trades
    while idx < m:
        ts = float(trades.timestamp[idx])
        end = idx + 1
        while end < m and float(trades.timestamp[end]) == ts:
            end += 1

        if ts - last_refit >= refit_every_days and len(state.ml_rows) >= cfg.residual.min_train_rows:
            if refit_ml(state, ts):
                last_refit = ts

        day_quotes = []
        day_snaps = []
        for k in range(idx, end):
            b_id = int(trades.bond_id[k])
            b_idx = state.bond_id_to_idx[b_id]
            spec = universe.bond_spec(b_idx)
            q = quote(state, spec, ts)
            snap = build_snapshot_for_quote(state, q)
            day_quotes.append(q)
            day_snaps.append(snap)

            if as_of is None:
                records.append(
                    {
                        "event_seq": int(trades.event_seq[k]),
                        "timestamp": ts,
                        "bond_id": q.bond_id,
                        "bucket": q.bucket,
                        "observed_spread_bps": float(trades.spread_bps[k]),
                        "spread_lo_bps": q.spread_lo,
                        "spread_point_bps": q.spread_point,
                        "spread_hi_bps": q.spread_hi,
                        "price_lo": q.price_lo,
                        "price_point": q.price_point,
                        "price_hi": q.price_hi,
                        "mu_comps_bps": q.mu_comps,
                        "mu_p_bps": q.mu_p,
                        "sd_p_bps": q.sd_p,
                        "delta_ml_bps": q.delta,
                        "n_eff": q.n_eff,
                        "abstain": q.abstain,
                        "low_evidence": q.bond_id in load_report.low_evidence_bond_ids,
                        "confidence_tag": q.confidence_tag,
                        "ml_clipped": q.ml_clipped,
                        "ml_rejected": q.ml_rejected,
                        "layers_fired": "|".join(q.layers_fired),
                    }
                )

        for offset, k in enumerate(range(idx, end)):
            ev = TradeEvent(
                event_seq=int(trades.event_seq[k]),
                bond_id=int(trades.bond_id[k]),
                timestamp=ts,
                spread_bps=float(trades.spread_bps[k]),
            )
            observe(state, ev, issued_quote=day_quotes[offset], snapshot_features=day_snaps[offset])

        idx = end

    if as_of is not None:
        if len(state.ml_rows) >= cfg.residual.min_train_rows:
            refit_ml(state, as_of)
        for b_idx in range(universe.n_bonds):
            spec = universe.bond_spec(b_idx)
            q = quote(state, spec, as_of)
            records.append(
                {
                    "timestamp": as_of,
                    "bond_id": q.bond_id,
                    "bucket": q.bucket,
                    "spread_lo_bps": q.spread_lo,
                    "spread_point_bps": q.spread_point,
                    "spread_hi_bps": q.spread_hi,
                    "price_lo": q.price_lo,
                    "price_point": q.price_point,
                    "price_hi": q.price_hi,
                    "mu_comps_bps": q.mu_comps,
                    "mu_p_bps": q.mu_p,
                    "sd_p_bps": q.sd_p,
                    "delta_ml_bps": q.delta,
                    "n_eff": q.n_eff,
                    "abstain": q.abstain,
                    "low_evidence": q.bond_id in load_report.low_evidence_bond_ids,
                    "confidence_tag": q.confidence_tag,
                    "ml_clipped": q.ml_clipped,
                    "ml_rejected": q.ml_rejected,
                    "layers_fired": "|".join(q.layers_fired),
                }
            )

    csv_cols = [
        "event_seq",
        "timestamp",
        "bond_id",
        "bucket",
        "observed_spread_bps",
        "spread_lo_bps",
        "spread_point_bps",
        "spread_hi_bps",
        "price_lo",
        "price_point",
        "price_hi",
        "mu_comps_bps",
        "mu_p_bps",
        "sd_p_bps",
        "delta_ml_bps",
        "n_eff",
        "abstain",
        "low_evidence",
        "confidence_tag",
        "ml_clipped",
        "ml_rejected",
        "layers_fired",
    ]
    if records:
        pd.DataFrame.from_records(records).to_csv(out_csv, index=False)
    else:
        pd.DataFrame(columns=csv_cols if as_of is None else [c for c in csv_cols if c not in ("event_seq", "observed_spread_bps")]).to_csv(out_csv, index=False)
    return out_csv


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="fairmark", description="FairMark-HB Valuation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    bench_p = sub.add_parser("benchmark", help="Run G1 + G2 benchmark suite")
    bench_p.add_argument("--profile", choices=["run", "full"], default="run")
    bench_p.add_argument("--out-dir", type=Path, default=Path("docs/results_run"))

    csv_p = sub.add_parser("quote-csv", help="Run FairMark-HB on unseen CSV bonds & trades")
    csv_p.add_argument("--bonds", type=Path, required=True)
    csv_p.add_argument("--trades", type=Path, required=True)
    csv_p.add_argument("--out", type=Path, required=True)
    csv_p.add_argument("--refit-days", type=int, default=20)
    csv_p.add_argument("--as-of", type=float, default=None)
    csv_p.add_argument("--default-unknown-sector", type=str, default=None)
    csv_p.add_argument("--robust-prints", action="store_true")

    args = parser.parse_args(argv)
    cfg = EngineConfig()

    if args.command == "benchmark":
        prof = RUN_PROFILE if args.profile == "run" else FULL_PROFILE
        results = run_benchmark_profile(
            profile_name=prof.name,
            seeds=prof.seeds,
            n_bonds=prof.n_bonds,
            n_days=prof.n_days,
            ml_refit_every_days=prof.ml_refit_every_days,
            burn_in_days=prof.burn_in_days,
            cfg=cfg,
        )
        manifest = build_run_manifest(results, cfg)
        write_results_bundle(results, args.out_dir, cfg)
        print(format_markdown_report(results, manifest))
        return 0

    if args.command == "quote-csv":
        csv_cfg = (
            EngineConfig(print_guard=PrintGuardConfig(enabled=True))
            if args.robust_prints
            else cfg
        )
        out = run_csv_pipeline(
            bonds_csv=args.bonds,
            trades_csv=args.trades,
            out_csv=args.out,
            refit_every_days=args.refit_days,
            as_of=args.as_of,
            default_unknown_sector=args.default_unknown_sector,
            cfg=csv_cfg,
        )
        print(f"Wrote {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
