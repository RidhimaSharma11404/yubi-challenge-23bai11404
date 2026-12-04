"""Minimal CSV loader for out-of-sample / unseen market data with quarantine & warnings.

Documented schema:
- bonds.csv: bond_id, issuer_id, sector, rating, tenor_years, coupon_pct[, day_count]
  (`sector` may be int 0..5 or name in SECTOR_NAMES; `rating` may be int 0..6, name in
  RATING_NAMES with optional +/- notch e.g. BBB-, or NR/unknown mapped to configurable default)
- trades.csv: bond_id, timestamp, spread_bps[, event_seq]
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import RATING_NAMES, SECTOR_NAMES, DayCount
from src.data.world import BondUniverse, TradeTape

_SECTOR_MAP = {name.lower(): idx for idx, name in enumerate(SECTOR_NAMES)}
_SECTOR_ALIASES: dict[str, int] = {
    "finance": 0,
    "financial": 0,
    "financial services": 0,
    "bank": 0,
    "banking": 0,
    "banks": 0,
    "insurance": 0,
    "industrial": 1,
    "manufacturing": 1,
    "aerospace": 1,
    "defense": 1,
    "transport": 1,
    "transportation": 1,
    "oil & gas": 2,
    "oil and gas": 2,
    "oil": 2,
    "gas": 2,
    "petroleum": 2,
    "utility": 3,
    "power": 3,
    "electric": 3,
    "water": 3,
    "tech": 4,
    "it": 4,
    "software": 4,
    "hardware": 4,
    "semiconductors": 4,
    "telecom": 4,
    "communications": 4,
    "health care": 5,
    "health": 5,
    "pharma": 5,
    "pharmaceuticals": 5,
    "biotech": 5,
    "medical": 5,
}
_SECTOR_LOOKUP = {**_SECTOR_ALIASES, **_SECTOR_MAP}
_RATING_MAP = {name.lower(): idx for idx, name in enumerate(RATING_NAMES)}
_VALID_DAY_COUNTS: tuple[DayCount, ...] = ("ACT/365", "ACT/360", "30/360")

REQUIRED_BOND_COLS = ("bond_id", "issuer_id", "sector", "rating", "tenor_years", "coupon_pct")
REQUIRED_TRADE_COLS = ("bond_id", "timestamp", "spread_bps")


@dataclass(frozen=True)
class LoadReport:
    """Quarantine and low-evidence diagnostics produced by `load_csv_world_with_report`."""

    rejected_rows: pd.DataFrame
    rejected_bonds: pd.DataFrame
    dropped_trades_count: int
    dropped_trade_reasons: dict[str, int]
    low_evidence_bond_ids: frozenset[int]


def _parse_int_field(val: Any) -> int | None:
    if pd.isna(val):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or not f.is_integer():
        return None
    return int(f)


def _parse_float_field(val: Any) -> float | None:
    if pd.isna(val):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _parse_category_value(val: Any, mapping: dict[str, int], max_idx: int) -> int | None:
    if pd.isna(val):
        return None
    int_code = _parse_int_field(val)
    if int_code is not None:
        return int_code if 0 <= int_code <= max_idx else None
    key = str(val).strip().lower()
    return mapping.get(key)


def _parse_sector_with_fallback(
    val: Any, default_sector_idx: int | None
) -> tuple[int | None, bool]:
    """Resolve sector codes/names/aliases; map unknown sectors only if fallback is enabled."""
    code = _parse_category_value(val, _SECTOR_LOOKUP, len(SECTOR_NAMES) - 1)
    if code is not None:
        return code, False
    if default_sector_idx is not None:
        return default_sector_idx, True
    return None, False


def _parse_rating_with_notches(
    val: Any, default_rating_idx: int
) -> tuple[int, bool]:
    """Normalize rating notches (e.g. BBB- -> BBB); map NR/unknown to default as low-evidence."""
    if pd.isna(val):
        return default_rating_idx, True
    int_code = _parse_int_field(val)
    if int_code is not None:
        if 0 <= int_code <= len(RATING_NAMES) - 1:
            return int_code, False
        return default_rating_idx, True

    raw = str(val).strip().lower()
    if raw in _RATING_MAP:
        return _RATING_MAP[raw], False
    stripped = raw.rstrip("+-")
    if stripped in _RATING_MAP:
        return _RATING_MAP[stripped], False
    return default_rating_idx, True


def _parse_day_count(val: Any, default_dc: DayCount) -> DayCount | None:
    if pd.isna(val):
        return default_dc
    s = str(val).strip()
    if s == "":
        return default_dc
    for dc in _VALID_DAY_COUNTS:
        if s == dc:
            return dc
    return None


def load_csv_world_with_report(
    bonds_csv: str | Path,
    trades_csv: str | Path,
    day_count: DayCount = "ACT/365",
    default_unknown_rating: str = "CCC",
    default_unknown_sector: str | None = None,
) -> tuple[BondUniverse, TradeTape, LoadReport]:
    """Load CSV files, normalizing ratings and quarantining invalid bond/trade rows."""
    default_rat_key = default_unknown_rating.strip().lower().rstrip("+-")
    if default_rat_key not in _RATING_MAP:
        raise ValueError(f"Invalid default_unknown_rating '{default_unknown_rating}'")
    default_rating_idx = _RATING_MAP[default_rat_key]

    default_sector_idx: int | None = None
    if default_unknown_sector is not None:
        default_sector_idx = _parse_category_value(
            default_unknown_sector, _SECTOR_LOOKUP, len(SECTOR_NAMES) - 1
        )
        if default_sector_idx is None:
            raise ValueError(f"Invalid default_unknown_sector '{default_unknown_sector}'")

    bonds_df = pd.read_csv(bonds_csv)
    trades_df = pd.read_csv(trades_csv)

    missing_b = [c for c in REQUIRED_BOND_COLS if c not in bonds_df.columns]
    if missing_b:
        raise ValueError(f"bonds CSV missing required columns: {missing_b}")
    missing_t = [c for c in REQUIRED_TRADE_COLS if c not in trades_df.columns]
    if missing_t:
        raise ValueError(f"trades CSV missing required columns: {missing_t}")

    if bonds_df.empty:
        raise ValueError("bonds CSV cannot be empty")

    has_dc_col = "day_count" in bonds_df.columns
    seen_ids: set[int] = set()

    valid_bid: list[int] = []
    valid_issuer: list[int] = []
    valid_sector: list[int] = []
    valid_rating: list[int] = []
    valid_tenor: list[float] = []
    valid_coupon: list[float] = []
    valid_dc: list[DayCount] = []
    low_evidence_ids: set[int] = set()
    rejected_bond_rows: list[dict[str, Any]] = []
    rejected_all_rows: list[dict[str, Any]] = []

    for row_idx, row in bonds_df.iterrows():
        reasons: list[str] = []
        bid = _parse_int_field(row["bond_id"])
        if bid is None:
            reasons.append("invalid_bond_id")
        elif bid in seen_ids:
            reasons.append("duplicate_bond_id")

        issuer = _parse_int_field(row["issuer_id"])
        if issuer is None:
            reasons.append("invalid_issuer_id")

        sec, sec_low_ev = _parse_sector_with_fallback(row["sector"], default_sector_idx)
        if sec is None:
            reasons.append("invalid_sector")

        rat, rat_low_ev = _parse_rating_with_notches(row["rating"], default_rating_idx)
        is_low_ev = sec_low_ev or rat_low_ev

        tenor = _parse_float_field(row["tenor_years"])
        if tenor is None or tenor <= 0.0:
            reasons.append("invalid_tenor_years")

        coupon = _parse_float_field(row["coupon_pct"])
        if coupon is None or coupon < 0.0:
            reasons.append("invalid_coupon_pct")

        dc_val = _parse_day_count(row["day_count"], day_count) if has_dc_col else day_count
        if dc_val is None:
            reasons.append("invalid_day_count")

        if reasons:
            rec = row.to_dict()
            rec["source_table"] = "bonds"
            rec["row_index"] = row_idx
            rec["reject_reason"] = ";".join(reasons)
            rejected_bond_rows.append(rec)
            rejected_all_rows.append(rec)
            continue

        assert (
            bid is not None
            and issuer is not None
            and sec is not None
            and tenor is not None
            and coupon is not None
            and dc_val is not None
        )
        seen_ids.add(bid)
        valid_bid.append(bid)
        valid_issuer.append(issuer)
        valid_sector.append(sec)
        valid_rating.append(rat)
        valid_tenor.append(tenor)
        valid_coupon.append(coupon)
        valid_dc.append(dc_val)
        if is_low_ev:
            low_evidence_ids.add(bid)

    rejected_bonds_df = pd.DataFrame(rejected_bond_rows)
    if not rejected_bonds_df.empty:
        warnings.warn(
            f"Quarantined {len(rejected_bonds_df)} invalid bond row(s) from {bonds_csv}",
            UserWarning,
            stacklevel=2,
        )
    if low_evidence_ids:
        warnings.warn(
            f"Mapped {len(low_evidence_ids)} bond(s) with NR/unknown rating or sector "
            "to fallback (flagged low-evidence)",
            UserWarning,
            stacklevel=2,
        )

    if not valid_bid:
        raise ValueError("No valid bonds remain in bonds CSV after validation")

    universe = BondUniverse(
        bond_id=np.asarray(valid_bid, dtype=np.int64),
        issuer_id=np.asarray(valid_issuer, dtype=np.int32),
        sector=np.asarray(valid_sector, dtype=np.int32),
        rating=np.asarray(valid_rating, dtype=np.int32),
        tenor_years=np.asarray(valid_tenor, dtype=np.float64),
        coupon_pct=np.asarray(valid_coupon, dtype=np.float64),
        day_count=valid_dc[0] if len(set(valid_dc)) == 1 else day_count,
        day_counts=tuple(valid_dc),
        low_evidence=np.asarray([b in low_evidence_ids for b in valid_bid], dtype=bool),
    )

    known_ids = set(valid_bid)
    drop_reasons: dict[str, int] = {}
    t_seq: list[int] = []
    t_bid: list[int] = []
    t_ts: list[float] = []
    t_sp: list[float] = []
    has_seq_col = "event_seq" in trades_df.columns

    for row_idx, row in trades_df.iterrows():
        t_reasons: list[str] = []
        bid = _parse_int_field(row["bond_id"])
        if bid is None or bid not in known_ids:
            t_reasons.append("unknown_or_quarantined_bond")

        ts = _parse_float_field(row["timestamp"])
        if ts is None:
            t_reasons.append("non_finite_timestamp")

        sp = _parse_float_field(row["spread_bps"])
        if sp is None:
            t_reasons.append("non_finite_spread")

        if t_reasons:
            for r_key in t_reasons:
                drop_reasons[r_key] = drop_reasons.get(r_key, 0) + 1
            t_rec = row.to_dict()
            t_rec["source_table"] = "trades"
            t_rec["row_index"] = row_idx
            t_rec["reject_reason"] = ";".join(t_reasons)
            rejected_all_rows.append(t_rec)
            continue

        assert bid is not None and ts is not None and sp is not None
        seq_val = _parse_int_field(row["event_seq"]) if has_seq_col else int(row_idx)
        if seq_val is None:
            seq_val = int(row_idx)

        t_seq.append(seq_val)
        t_bid.append(bid)
        t_ts.append(ts)
        t_sp.append(sp)

    total_dropped = sum(drop_reasons.values())
    if total_dropped > 0:
        warnings.warn(
            f"Quarantined {total_dropped} invalid trade row(s): {drop_reasons}",
            UserWarning,
            stacklevel=2,
        )

    if t_seq:
        order = np.lexsort((np.asarray(t_seq, dtype=np.int64), np.asarray(t_ts, dtype=np.float64)))
        trades = TradeTape(
            event_seq=np.asarray(t_seq, dtype=np.int64)[order],
            bond_id=np.asarray(t_bid, dtype=np.int64)[order],
            timestamp=np.asarray(t_ts, dtype=np.float64)[order],
            spread_bps=np.asarray(t_sp, dtype=np.float64)[order],
        )
    else:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        trades = TradeTape(empty_i64, empty_i64, empty_f64, empty_f64)

    report = LoadReport(
        rejected_rows=pd.DataFrame(rejected_all_rows),
        rejected_bonds=rejected_bonds_df,
        dropped_trades_count=total_dropped,
        dropped_trade_reasons=drop_reasons,
        low_evidence_bond_ids=frozenset(low_evidence_ids),
    )
    return universe, trades, report


def load_csv_world(
    bonds_csv: str | Path,
    trades_csv: str | Path,
    day_count: DayCount = "ACT/365",
    default_unknown_rating: str = "CCC",
    default_unknown_sector: str | None = None,
) -> tuple[BondUniverse, TradeTape]:
    """Load observable bonds and trades CSV files into `(BondUniverse, TradeTape)`."""
    universe, trades, _ = load_csv_world_with_report(
        bonds_csv,
        trades_csv,
        day_count=day_count,
        default_unknown_rating=default_unknown_rating,
        default_unknown_sector=default_unknown_sector,
    )
    return universe, trades
