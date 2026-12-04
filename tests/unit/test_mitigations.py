"""Unit tests for unseen-sector normalization/fallback and adversarial print guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cli import main as cli_main
from src.config import EngineConfig, PrintGuardConfig
from src.data.loader import load_csv_world_with_report
from src.data.world import BondUniverse, TradeEvent
from src.engine import EngineState, observe, quote


def test_config_hash_unchanged_when_print_guard_disabled() -> None:
    assert EngineConfig().config_hash() == "95f2f66238b2d4ed"
    enabled_cfg = EngineConfig(print_guard=PrintGuardConfig(enabled=True))
    assert enabled_cfg.config_hash() != EngineConfig().config_hash()


def test_sector_aliases_and_optional_unknown_sector_fallback(tmp_path: Path) -> None:
    bonds_df = pd.DataFrame(
        {
            "bond_id": [1, 2, 3, 4, 5, 6, 7],
            "issuer_id": [10, 11, 12, 13, 14, 15, 16],
            "sector": [
                "Finance",
                "Manufacturing",
                "Oil & Gas",
                "Utility",
                "Tech",
                "Health Care",
                "Consumer Discretionary",
            ],
            "rating": ["AA", "A", "BBB", "BBB", "A", "AA", "BBB"],
            "tenor_years": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 5.5],
            "coupon_pct": [4.5, 4.8, 5.1, 5.0, 4.2, 4.0, 5.2],
        }
    )
    trades_df = pd.DataFrame(
        {
            "bond_id": [1, 2, 7],
            "timestamp": [1.0, 2.0, 3.0],
            "spread_bps": [80.0, 120.0, 145.0],
        }
    )
    b_path = tmp_path / "bonds.csv"
    t_path = tmp_path / "trades.csv"
    bonds_df.to_csv(b_path, index=False)
    trades_df.to_csv(t_path, index=False)

    # Default mode: aliases resolve cleanly; genuinely unknown sector quarantines
    with pytest.warns(UserWarning):
        u_strict, _, rep_strict = load_csv_world_with_report(b_path, t_path)
    assert u_strict.bond_id.tolist() == [1, 2, 3, 4, 5, 6]
    assert u_strict.sector.tolist() == [0, 1, 2, 3, 4, 5]
    assert len(rep_strict.rejected_bonds) == 1
    assert u_strict.low_evidence is not None and not any(u_strict.low_evidence.tolist())

    # Opt-in fallback mode: novel sector loads as fallback & marks low_evidence
    with pytest.warns(UserWarning):
        u_fb, _, rep_fb = load_csv_world_with_report(
            b_path, t_path, default_unknown_sector="Industrials"
        )
    assert u_fb.bond_id.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert u_fb.sector[-1] == 1
    assert rep_fb.low_evidence_bond_ids == frozenset({7})

    # Verify confidence tag on fallback-sector bond is capped at LOW
    st = EngineState(u_fb, EngineConfig())
    for i in range(25):
        st.conformal.observe(
            bucket="illiquid",
            y_spread=120.0 + (i % 3),
            mu_a=120.0,
            sd_p=5.0,
            issued_bounds_by_level={lvl: (100.0, 140.0) for lvl in st.cfg.conformal.levels},
        )
    observe(st, TradeEvent(0, 2, 1.0, 120.0))
    observe(st, TradeEvent(1, 7, 2.0, 121.0))
    q_unknown_sec = quote(st, u_fb.bond_spec(6), 3.0)
    assert q_unknown_sec.confidence_tag == "LOW"


def test_adversarial_print_guard_quarantines_spoof_and_allows_market_shift() -> None:
    u = BondUniverse(
        bond_id=np.array([1, 2], dtype=np.int64),
        issuer_id=np.array([1, 2], dtype=np.int32),
        sector=np.array([0, 0], dtype=np.int32),
        rating=np.array([3, 3], dtype=np.int32),
        tenor_years=np.array([5.0, 5.2], dtype=np.float64),
        coupon_pct=np.array([5.0, 5.0], dtype=np.float64),
    )
    cfg = EngineConfig(print_guard=PrintGuardConfig(enabled=True))
    st = EngineState(u, cfg)

    # Calibrate bucket scores so conformal guard is armed (>= 20 scores)
    for i in range(25):
        st.conformal.observe(
            bucket="illiquid",
            y_spread=140.0 + (i % 4),
            mu_a=140.0,
            sd_p=8.0,
            issued_bounds_by_level={lvl: (120.0, 160.0) for lvl in cfg.conformal.levels},
        )

    observe(st, TradeEvent(0, 1, 1.0, 140.0))
    observe(st, TradeEvent(1, 2, 1.5, 142.0))

    # Inject a manipulative wash print (+3500 bps) against quote for bond 1
    q_pre = quote(st, u.bond_spec(0), 2.0)
    observe(st, TradeEvent(2, 1, 2.0, 3500.0), issued_quote=q_pre)

    assert st.quarantined_prints == 1
    assert st.last_trade_spread[0] == 140.0
    q_after_spoof = quote(st, u.bond_spec(0), 3.0)
    assert abs(q_after_spoof.spread_point - 140.0) < 20.0

    # Normal +150 bps regime shift passes cleanly (140 -> 290, diff = 150 <= 250)
    observe(st, TradeEvent(3, 1, 3.0, 290.0), issued_quote=q_after_spoof)
    assert st.quarantined_prints == 1
    assert st.last_trade_spread[0] == 290.0


def test_cli_quote_csv_with_unknown_sector_and_robust_prints(tmp_path: Path) -> None:
    bonds_df = pd.DataFrame(
        {
            "bond_id": [1, 2],
            "issuer_id": [10, 20],
            "sector": ["Real Estate", "Tech"],
            "rating": ["BBB+", "NR"],
            "tenor_years": [6.0, 4.0],
            "coupon_pct": [5.0, 6.0],
        }
    )
    trades_df = pd.DataFrame(
        {
            "bond_id": [1, 2],
            "timestamp": [1.0, 2.0],
            "spread_bps": [135.0, 220.0],
        }
    )
    b_path = tmp_path / "bonds.csv"
    t_path = tmp_path / "trades.csv"
    o_path = tmp_path / "quotes.csv"
    bonds_df.to_csv(b_path, index=False)
    trades_df.to_csv(t_path, index=False)

    with pytest.warns(UserWarning):
        rc = cli_main(
            [
                "quote-csv",
                "--bonds",
                str(b_path),
                "--trades",
                str(t_path),
                "--out",
                str(o_path),
                "--default-unknown-sector",
                "Industrials",
                "--robust-prints",
            ]
        )
    assert rc == 0
    out_df = pd.read_csv(o_path)
    assert len(out_df) == 2
    assert bool(out_df.loc[out_df["bond_id"] == 1, "low_evidence"].iloc[0]) is True
    assert bool(out_df.loc[out_df["bond_id"] == 2, "low_evidence"].iloc[0]) is True
