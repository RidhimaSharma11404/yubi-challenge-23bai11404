"""Regression tests for robust CSV loading, quarantine, per-bond day_count, and NaN safety."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cli import main as cli_main
from src.cli import run_csv_pipeline
from src.config import EngineConfig
from src.data.loader import load_csv_world_with_report
from src.data.world import BondSpec, BondUniverse, TradeEvent
from src.engine import EngineState, observe, quote, quote_batch


def test_loader_quarantines_bad_rows_normalizes_notches_and_nr_low_evidence(tmp_path: Path) -> None:
    bonds_df = pd.DataFrame(
        {
            "bond_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "issuer_id": [10, 11, 12, 13, 14, 15, 16, 17],
            "sector": [
                "Financials",
                "Energy",
                "Utilities",
                "Energy",
                "Energy",
                "BadSector",
                "Healthcare",
                "Technology",
            ],
            "rating": ["BBB", "BB", "A", "BBB", "NR", "A", "AA+", "BBB-"],
            "tenor_years": [0.0, float("nan"), 5.0, 7.0, 6.0, 4.0, 10.0, 5.0],
            "coupon_pct": [5.0, 5.0, float("nan"), -1.5, 4.0, 4.0, 5.5, 4.5],
            "day_count": [
                "ACT/365",
                "ACT/365",
                "ACT/365",
                "ACT/365",
                "ACT/365",
                "ACT/365",
                "ACT/360",
                "30/360",
            ],
        }
    )
    # Bonds 1,2,3,4,6 are invalid (tenor=0, NaN tenor, NaN coupon, neg coupon, bad sector).
    # Bond 5 has NR rating -> mapped to configurable default ("BB") & flagged low-evidence.
    # Bonds 7 & 8 normalize AA+ -> AA (1) and BBB- -> BBB (3) with distinct day_count conventions.
    trades_df = pd.DataFrame(
        {
            "bond_id": [8, 1, 7, 7, 5, 999],
            "timestamp": [5.0, 2.0, 1.0, 3.0, 4.5, 2.5],
            "spread_bps": [110.0, 150.0, 95.0, float("nan"), 210.0, 180.0],
        }
    )
    b_path = tmp_path / "bonds.csv"
    t_path = tmp_path / "trades.csv"
    o_path = tmp_path / "quotes.csv"
    bonds_df.to_csv(b_path, index=False)
    trades_df.to_csv(t_path, index=False)

    with pytest.warns(UserWarning):
        u_def, _, rep_def = load_csv_world_with_report(b_path, t_path)
    # Default for NR/unknown is conservative CCC (6), flagged low_evidence
    assert u_def.rating[0] == 6
    assert u_def.low_evidence is not None and u_def.low_evidence.tolist() == [True, False, False]
    assert rep_def.low_evidence_bond_ids == frozenset({5})

    # Verify NR bond's confidence tag is capped at LOW even with calibrated comps
    st_cap = EngineState(u_def, EngineConfig())
    for i in range(25):
        st_cap.conformal.observe(
            bucket="illiquid",
            y_spread=200.0 + (i % 4),
            mu_a=200.0,
            sd_p=5.0,
            issued_bounds_by_level={lvl: (180.0, 220.0) for lvl in st_cap.cfg.conformal.levels},
        )
    observe(st_cap, TradeEvent(0, 7, 1.0, 100.0))
    observe(st_cap, TradeEvent(1, 5, 2.0, 500.0))
    q_nr = quote(st_cap, u_def.bond_spec(0), 3.0)
    assert q_nr.confidence_tag == "LOW"

    with pytest.warns(UserWarning):
        u, tape, rep = load_csv_world_with_report(b_path, t_path, default_unknown_rating="BB")

    assert len(rep.rejected_bonds) == 5
    assert u.bond_id.tolist() == [5, 7, 8]
    # Bond 5 (NR -> BB=4), Bond 7 (AA+ -> AA=1), Bond 8 (BBB- -> BBB=3)
    assert u.rating.tolist() == [4, 1, 3]
    assert rep.low_evidence_bond_ids == frozenset({5})
    assert u.day_counts == ("ACT/365", "ACT/360", "30/360")
    assert rep.dropped_trades_count == 3  # bond 1 quarantined, bond 999 unknown, bond 7 NaN spread
    assert len(rep.rejected_rows) == 8  # 5 bonds + 3 trades
    # Valid trades sorted chronologically: ts 1.0 (7), 4.5 (5), 5.0 (8)
    assert tape.timestamp.tolist() == [1.0, 4.5, 5.0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rc = cli_main(["quote-csv", "--bonds", str(b_path), "--trades", str(t_path), "--out", str(o_path)])
    assert rc == 0
    rej_path = tmp_path / "rejected_rows.csv"
    assert rej_path.exists()
    rej_df = pd.read_csv(rej_path)
    assert set(rej_df["source_table"]) == {"bonds", "trades"}

    out_df = pd.read_csv(o_path)
    assert len(out_df) == 3
    assert bool(out_df.loc[out_df["bond_id"] == 5, "low_evidence"].iloc[0]) is True
    assert bool(out_df.loc[out_df["bond_id"] == 7, "low_evidence"].iloc[0]) is False
    for col in ("spread_point_bps", "price_point", "price_lo", "price_hi"):
        assert not out_df[col].isna().any()


def test_loader_empty_trades_and_single_bond(tmp_path: Path) -> None:
    bonds_df = pd.DataFrame(
        {
            "bond_id": [100],
            "issuer_id": [1],
            "sector": ["Utilities"],
            "rating": ["A"],
            "tenor_years": [5.0],
            "coupon_pct": [5.0],
        }
    )
    trades_df = pd.DataFrame(columns=["bond_id", "timestamp", "spread_bps"])
    b_path = tmp_path / "bonds.csv"
    t_path = tmp_path / "trades.csv"
    o_path = tmp_path / "quotes.csv"
    bonds_df.to_csv(b_path, index=False)
    trades_df.to_csv(t_path, index=False)

    run_csv_pipeline(b_path, t_path, o_path)
    assert pd.read_csv(o_path).empty

    o_asof = tmp_path / "quotes_asof.csv"
    run_csv_pipeline(b_path, t_path, o_asof, as_of=10.0)
    asof_df = pd.read_csv(o_asof)
    assert len(asof_df) == 1
    assert math.isfinite(float(asof_df.loc[0, "price_point"]))


def test_per_bond_day_count_and_quote_pricing_fallback_and_nan_observe() -> None:
    u = BondUniverse(
        bond_id=np.array([1, 2], dtype=np.int64),
        issuer_id=np.array([1, 2], dtype=np.int32),
        sector=np.array([0, 0], dtype=np.int32),
        rating=np.array([3, 3], dtype=np.int32),
        tenor_years=np.array([5.0, 5.0], dtype=np.float64),
        coupon_pct=np.array([5.0, 5.0], dtype=np.float64),
        day_counts=("ACT/365", "ACT/360"),
    )
    state = EngineState(u, EngineConfig())
    observe(state, TradeEvent(0, 1, 1.0, 150.0))
    # NaN spread must NOT overwrite last_trade_spread
    observe(state, TradeEvent(1, 1, 2.0, float("nan")))
    assert state.last_trade_spread[0] == 150.0

    q1 = quote(state, u.bond_spec(0), 3.0)
    q2 = quote(state, u.bond_spec(1), 3.0)
    # Different day_counts must yield distinct prices rather than copying row 0
    assert q1.price_point != q2.price_point
    batch = quote_batch(state, np.array([0, 1], dtype=np.int64), 3.0)
    assert batch.day_counts == ("ACT/365", "ACT/360")

    # Direct invalid BondSpec inside quote() triggers NaN-free abstain fallback instead of raising
    bad_spec = BondSpec(bond_id=1, issuer_id=1, sector=0, rating=3, tenor_years=-1.0, coupon_pct=5.0)
    q_bad = quote(state, bad_spec, 3.0)
    assert q_bad.abstain is True
    assert q_bad.pricing_failed is True
    assert math.isfinite(q_bad.price_point) and math.isfinite(q_bad.price_lo) and math.isfinite(q_bad.price_hi)
