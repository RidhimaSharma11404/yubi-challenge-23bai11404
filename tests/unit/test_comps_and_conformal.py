"""Unit tests for L1 comps, L3 conformal quantile/ACI, batch parity, and CSV CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.cli import run_csv_pipeline
from src.comps import find_comps_batch, find_comps_single
from src.config import CompsConfig, ConformalConfig, EngineConfig
from src.conformal import MondrianACI, conformal_quantile
from src.data.generator import G1Config, generate_g1
from src.data.world import BondUniverse
from src.engine import EngineState, observe, quote, quote_batch


def _tiny_universe(n: int = 5) -> BondUniverse:
    return BondUniverse(
        bond_id=np.arange(n, dtype=np.int64),
        issuer_id=np.arange(n, dtype=np.int32),
        sector=np.zeros(n, dtype=np.int32),
        rating=np.full(n, 3, dtype=np.int32),
        tenor_years=np.full(n, 5.0, dtype=np.float64),
        coupon_pct=np.full(n, 5.0, dtype=np.float64),
    )


def test_comps_self_exclusion_and_tie_break_determinism() -> None:
    u = _tiny_universe(6)
    last_ts = np.array([9.0, 9.0, 9.0, 9.0, 9.0, 9.0], dtype=np.float64)
    last_sp = np.array([999.0, 110.0, 120.0, 130.0, 140.0, 150.0], dtype=np.float64)
    cfg = CompsConfig(top_k=3)

    res = find_comps_single(
        bond=u.bond_spec(0),
        t=10.0,
        universe=u,
        last_trade_ts=last_ts,
        last_trade_spread=last_sp,
        cfg=cfg,
    )
    # Target bond 0 (with outlier 999.0) must NEVER appear in comps
    assert 0 not in set(res.comp_bond_ids.tolist())
    # All peers have identical distance 0.0 -> deterministic tie-break selects lowest bond_ids [1, 2, 3]
    assert res.comp_bond_ids.tolist() == [1, 2, 3]


def test_quantile_formula_matches_brute_force() -> None:
    rng = np.random.Generator(np.random.PCG64(123))
    for n in (20, 37, 100, 250):
        scores = rng.exponential(scale=1.5, size=n).tolist()
        for alpha_t in (0.01, 0.05, 0.10, 0.25, 0.70):
            got = conformal_quantile(scores, alpha_t=alpha_t, min_scores=20)
            s_sorted = sorted(scores)
            rank_idx = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha_t)))) - 1
            expected = s_sorted[rank_idx]
            assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12)


def test_aci_alpha_below_zero_goes_infinite_and_levels_independent() -> None:
    cfg = ConformalConfig(levels=(0.80, 0.90, 0.95), eta=0.05, min_scores_for_finite=20)
    aci = MondrianACI(cfg)

    # Seed 25 finite scores in liquid bucket
    for i in range(25):
        aci.observe(
            bucket="liquid",
            y_spread=100.0 + (i % 5),
            mu_a=100.0,
            sd_p=10.0,
            issued_bounds_by_level={lvl: (90.0, 110.0) for lvl in cfg.levels},
        )

    # Force misses on 0.90 only until alpha_t <= 0
    for _ in range(10):
        lo90, hi90, _ = aci.predict_spread_bounds("liquid", mu_a=100.0, sd_p=10.0, level=0.90)
        lo80, hi80, _ = aci.predict_spread_bounds("liquid", mu_a=100.0, sd_p=10.0, level=0.80)
        aci.observe(
            bucket="liquid",
            y_spread=500.0,
            mu_a=100.0,
            sd_p=10.0,
            issued_bounds_by_level={0.80: (lo80, hi80), 0.90: (100.0, 101.0), 0.95: (0.0, 999.0)},
        )

    assert aci.buckets["liquid"].levels[0.90].alpha_t <= 0.0
    lo_inf, hi_inf, q_inf = aci.predict_spread_bounds("liquid", 100.0, 10.0, level=0.90)
    assert math.isinf(q_inf) and lo_inf == -float("inf") and hi_inf == float("inf")
    # 0.95 level was covered every time -> remains finite and uncorrupted
    lo95, hi95, q95 = aci.predict_spread_bounds("liquid", 100.0, 10.0, level=0.95)
    assert math.isfinite(q95) and math.isfinite(lo95) and math.isfinite(hi95)

    # Verify alpha_t >= 1 returns smallest score
    aci.buckets["liquid"].levels[0.80].alpha_t = 1.05
    _, _, q_min = aci.predict_spread_bounds("liquid", 100.0, 10.0, level=0.80)
    assert math.isclose(q_min, min(aci.buckets["liquid"].scores), rel_tol=1e-12)


def test_get_radius_multiplier_matches_conformal_quantile_across_regimes() -> None:
    cfg = ConformalConfig(levels=(0.90,), min_scores_for_finite=20)
    aci = MondrianACI(cfg)
    # Below 20 scores -> both return +inf
    for i in range(10):
        aci.buckets["liquid"].append_score(float(i + 1))
    assert math.isinf(aci.get_radius_multiplier("liquid", 0.90))
    assert math.isinf(conformal_quantile(aci.buckets["liquid"].scores, 0.10, 20))

    # Populate >= 20 scores and compare across alpha_t <= 0, (0, 1), >= 1
    for i in range(10, 35):
        aci.buckets["liquid"].append_score(float(i) * 0.37)

    for alpha_t in (-0.05, 0.0, 0.04, 0.10, 0.35, 1.0, 1.2):
        aci.buckets["liquid"].levels[0.90].alpha_t = alpha_t
        q_aci = aci.get_radius_multiplier("liquid", 0.90)
        q_fn = conformal_quantile(aci.buckets["liquid"].scores, alpha_t, 20)
        assert q_aci == q_fn


def test_comps_excludes_peer_trade_at_exact_query_time_t() -> None:
    u = _tiny_universe(4)
    # Peer 1 traded at t=10.0 (exact query time), peers 2 & 3 traded at t=9.0 (< t)
    last_ts = np.array([float("nan"), 10.0, 9.0, 9.0], dtype=np.float64)
    last_sp = np.array([float("nan"), 999.0, 120.0, 140.0], dtype=np.float64)
    cfg = CompsConfig(top_k=3)

    single = find_comps_single(u.bond_spec(0), 10.0, u, last_ts, last_sp, cfg)
    assert 1 not in set(single.comp_bond_ids.tolist())
    assert single.comp_bond_ids.tolist() == [2, 3]
    assert math.isclose(single.mu_comps, 130.0, rel_tol=1e-12)

    batch = find_comps_batch(
        query_bond_ids=np.array([0], dtype=np.int64),
        query_tenors=np.array([5.0], dtype=np.float64),
        query_ratings=np.array([3], dtype=np.int32),
        query_sectors=np.array([0], dtype=np.int32),
        query_coupons=np.array([5.0], dtype=np.float64),
        t=10.0,
        universe=u,
        last_trade_ts=last_ts,
        last_trade_spread=last_sp,
        cfg=cfg,
    )
    assert math.isclose(float(batch.mu_comps[0]), 130.0, rel_tol=1e-12)


def test_batch_path_matches_single_bond_path_numerically() -> None:
    cfg = EngineConfig()
    world = generate_g1(G1Config(n_bonds=120, n_days=40, seed=7))
    state = EngineState(world.universe, cfg)
    for i in range(world.trades.n_trades):
        ev = world.trades.event_at(i)
        idx = state.bond_id_to_idx[ev.bond_id]
        q = quote(state, world.universe.bond_spec(idx), ev.timestamp)
        observe(state, ev, issued_quote=q)

    t_q = 41.0
    indices = np.arange(0, 60, dtype=np.int64)
    batch = quote_batch(state, indices, t=t_q)
    for row, idx in enumerate(indices):
        single = quote(state, world.universe.bond_spec(int(idx)), t=t_q)
        assert batch.buckets[row] == single.bucket
        assert math.isclose(batch.mu_p[row], single.mu_p, rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(batch.sd_p[row], single.sd_p, rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(batch.mu_a[row], single.mu_a, rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(batch.n_eff[row], single.n_eff, rel_tol=1e-10, abs_tol=1e-10)


def test_csv_loader_and_cli_smoke(tmp_path: Path) -> None:
    bonds_df = pd.DataFrame(
        {
            "bond_id": [10, 20, 30],
            "issuer_id": [1, 2, 3],
            "sector": ["Financials", "Energy", "Utilities"],
            "rating": ["BBB", "BB", "A"],
            "tenor_years": [5.0, 7.0, 10.0],
            "coupon_pct": [5.0, 6.5, 4.5],
        }
    )
    trades_df = pd.DataFrame(
        {
            "bond_id": [10, 20, 10, 30],
            "timestamp": [1.0, 2.0, 3.0, 4.0],
            "spread_bps": [125.0, 215.0, 130.0, 95.0],
        }
    )
    b_path = tmp_path / "bonds.csv"
    t_path = tmp_path / "trades.csv"
    o_path = tmp_path / "quotes.csv"
    bonds_df.to_csv(b_path, index=False)
    trades_df.to_csv(t_path, index=False)

    run_csv_pipeline(b_path, t_path, o_path)
    out_df = pd.read_csv(o_path)
    assert len(out_df) == 4
    assert {"spread_point_bps", "price_point", "bucket", "abstain"}.issubset(out_df.columns)
    assert bool(out_df.loc[0, "abstain"]) is True


def test_csv_as_of_replays_strictly_earlier_trades_only(tmp_path: Path) -> None:
    bonds_df = pd.DataFrame(
        {
            "bond_id": [1, 2, 3],
            "issuer_id": [1, 2, 3],
            "sector": ["Financials", "Financials", "Energy"],
            "rating": ["BBB", "BBB", "BB"],
            "tenor_years": [5.0, 6.0, 7.0],
            "coupon_pct": [5.0, 5.2, 6.0],
        }
    )
    full_trades = pd.DataFrame(
        {
            "bond_id": [1, 2, 1, 3, 2],
            "timestamp": [5.0, 10.0, 15.0, 25.0, 39.0],
            "spread_bps": [120.0, 125.0, 130.0, 999.0, 888.0],
        }
    )
    trunc_trades = full_trades[full_trades["timestamp"] < 20.0].copy()

    b_path = tmp_path / "bonds.csv"
    t_full = tmp_path / "trades_full.csv"
    t_trunc = tmp_path / "trades_trunc.csv"
    o_full = tmp_path / "out_full.csv"
    o_trunc = tmp_path / "out_trunc.csv"
    o_edge = tmp_path / "out_edge.csv"

    bonds_df.to_csv(b_path, index=False)
    full_trades.to_csv(t_full, index=False)
    trunc_trades.to_csv(t_trunc, index=False)

    run_csv_pipeline(b_path, t_full, o_full, as_of=20.0)
    run_csv_pipeline(b_path, t_trunc, o_trunc, as_of=20.0)
    pd.testing.assert_frame_equal(pd.read_csv(o_full), pd.read_csv(o_trunc))

    # as_of equal to the last trade timestamp (39.0) must also succeed without LookaheadError
    run_csv_pipeline(b_path, t_full, o_edge, as_of=39.0)
    edge_df = pd.read_csv(o_edge)
    assert len(edge_df) == 3
    assert edge_df["price_point"].notna().all()
