"""Automated proofs for invariants I3..I12, pure quote, and latent-field isolation."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.config import EngineConfig, HierarchyConfig, PricingConfig, ResidualConfig
from src.data.generator import G1Config, generate_g1
from src.data.world import BondUniverse, LookaheadError, NoLookaheadStore
from src.engine import EngineState, observe, quote
from src.evaluate import evaluate_world
from src.hierarchy import HierarchyStats, fuse_posterior
from src.pricing import price_from_spread, price_interval_from_spreads
from src.report import compute_output_hash
from src.residual import apply_safety_gate


# I3: lo <= point <= hi, price > 0 (Hypothesis with fixed seed and derandomize=True)
@given(
    spread_pt=st.floats(min_value=-50.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
    half_w=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    tenor=st.floats(min_value=0.25, max_value=40.0, allow_nan=False, allow_infinity=False),
    coupon=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, max_examples=100)
def test_i3_interval_order_and_positive_price(
    spread_pt: float, half_w: float, tenor: float, coupon: float
) -> None:
    cfg = PricingConfig()
    s_lo = spread_pt - half_w
    s_hi = spread_pt + half_w
    p_lo, p_pt, p_hi = price_interval_from_spreads(s_lo, spread_pt, s_hi, tenor, coupon, cfg)
    assert s_lo <= spread_pt <= s_hi
    assert p_lo <= p_pt <= p_hi
    assert p_lo > 0.0 and p_pt > 0.0 and p_hi > 0.0


# I4: price strictly decreasing in spread
@given(
    s1=st.floats(min_value=-100.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
    ds=st.floats(min_value=0.01, max_value=500.0, allow_nan=False, allow_infinity=False),
    tenor=st.floats(min_value=0.25, max_value=40.0, allow_nan=False, allow_infinity=False),
    coupon=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, max_examples=100)
def test_i4_price_strictly_decreasing_in_spread(
    s1: float, ds: float, tenor: float, coupon: float
) -> None:
    s2 = s1 + ds
    p1 = price_from_spread(s1, tenor, coupon)
    p2 = price_from_spread(s2, tenor, coupon)
    assert p2 < p1


# I5: posterior sd <= prior sd
@given(
    prior_var=st.floats(min_value=1.0, max_value=20000.0, allow_nan=False, allow_infinity=False),
    mu_comps=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    var_comps=st.floats(min_value=1.0, max_value=10000.0, allow_nan=False, allow_infinity=False),
    n_eff=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    own_spread=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    own_age=st.floats(min_value=0.1, max_value=200.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, max_examples=100)
def test_i5_posterior_sd_leq_prior_sd(
    prior_var: float,
    mu_comps: float,
    var_comps: float,
    n_eff: float,
    own_spread: float,
    own_age: float,
) -> None:
    res = fuse_posterior(
        prior_mean=150.0,
        prior_var=prior_var,
        mu_comps=mu_comps,
        var_comps=var_comps,
        n_eff=n_eff,
        own_spread=own_spread,
        own_age_days=own_age,
    )
    assert res.sd_p <= res.prior_sd + 1e-12


# I6: sd non-decreasing in trade age (metamorphic)
@given(
    age1=st.floats(min_value=0.5, max_value=100.0, allow_nan=False, allow_infinity=False),
    delta_age=st.floats(min_value=0.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    n_eff=st.floats(min_value=0.0, max_value=15.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, max_examples=100)
def test_i6_sd_non_decreasing_in_trade_age(age1: float, delta_age: float, n_eff: float) -> None:
    cfg = HierarchyConfig()
    age2 = min(cfg.max_own_age_days, age1 + delta_age)
    r1 = fuse_posterior(150.0, 4000.0, 140.0, 200.0, n_eff, 145.0, age1, cfg)
    r2 = fuse_posterior(150.0, 4000.0, 140.0, 200.0, n_eff, 145.0, age2, cfg)
    assert r2.sd_p >= r1.sd_p - 1e-12


# I7: empty cell returns global prior (exact equality)
def test_i7_empty_cell_returns_global_prior_exact() -> None:
    cfg = HierarchyConfig()
    stats = HierarchyStats()
    stats.update(sector=0, rating=2, spread_bps=120.0)
    stats.update(sector=0, rating=2, spread_bps=140.0)
    stats.update(sector=1, rating=3, spread_bps=180.0)

    g_mean, g_var = stats.global_prior(cfg)
    c_mean, c_var = stats.cell_prior(sector=5, rating=6, cfg=cfg)
    assert c_mean == g_mean
    assert c_var == g_var


# I8: no lookahead (NoLookaheadStore raises on timestamp >= t + full causal pipeline)
def test_i8_no_lookahead_and_strict_isolation() -> None:
    world = generate_g1(G1Config(n_bonds=80, n_days=40, seed=11))
    # Verify BondUniverse has no latent fields
    assert not hasattr(world.universe, "latent_liquidity")
    assert not hasattr(world.universe, "latent_tier")
    assert not hasattr(world.universe, "true_spread_at_trade")

    store = NoLookaheadStore(world.universe, world.trades)
    state = EngineState(world.universe, EngineConfig())

    unique_ts = sorted(set(world.trades.timestamp.tolist()))
    for ts in unique_ts:
        store.set_query_time(ts)
        # Reading future trades must raise LookaheadError
        with pytest.raises(LookaheadError):
            store.read_trades_before(ts + 1.0)
        # Reading a trade at ts or later directly must raise LookaheadError
        future_indices = np.flatnonzero(world.trades.timestamp >= ts)
        if future_indices.size > 0:
            with pytest.raises(LookaheadError):
                store.read_trade_slice(int(future_indices[0]))

        # All strictly earlier trades match state.max_observed_ts < ts
        if state.max_observed_ts >= 0:
            assert state.max_observed_ts < ts

        day_idx = np.flatnonzero(world.trades.timestamp == ts)
        day_quotes = []
        for k in day_idx:
            ev = world.trades.event_at(int(k))
            b_idx = state.bond_id_to_idx[ev.bond_id]
            q = quote(state, world.universe.bond_spec(b_idx), ts)
            day_quotes.append((ev, q))
        for ev, q in day_quotes:
            observe(state, ev, issued_quote=q)


def test_quote_is_pure_without_mutation() -> None:
    world = generate_g1(G1Config(n_bonds=50, n_days=25, seed=3))
    state = EngineState(world.universe, EngineConfig())
    for i in range(min(40, world.trades.n_trades)):
        ev = world.trades.event_at(i)
        idx = state.bond_id_to_idx[ev.bond_id]
        q = quote(state, world.universe.bond_spec(idx), ev.timestamp)
        observe(state, ev, issued_quote=q)

    before_ts = state.last_trade_ts.copy()
    before_sp = state.last_trade_spread.copy()
    before_n = state.hierarchy_stats.n_total
    before_alpha = copy.deepcopy(state.conformal.buckets["liquid"].levels[0.90].alpha_t)

    _ = quote(state, world.universe.bond_spec(0), 26.0)
    assert np.array_equal(before_ts, state.last_trade_ts, equal_nan=True)
    assert np.array_equal(before_sp, state.last_trade_spread, equal_nan=True)
    assert before_n == state.hierarchy_stats.n_total
    assert before_alpha == state.conformal.buckets["liquid"].levels[0.90].alpha_t


# I9: replay determinism (run twice, SHA-256 hash on rounded outputs)
def test_i9_replay_determinism() -> None:
    cfg = EngineConfig()
    w1 = generate_g1(G1Config(n_bonds=120, n_days=60, seed=100))
    w2 = generate_g1(G1Config(n_bonds=120, n_days=60, seed=100))
    r1 = evaluate_world(w1, cfg=cfg, ml_refit_every_days=20, burn_in_days=20, run_baselines=True)
    r2 = evaluate_world(w2, cfg=cfg, ml_refit_every_days=20, burn_in_days=20, run_baselines=True)

    h1 = compute_output_hash({"rows": r1.row_metrics, "ml": r1.ml_diagnostics}, decimals=6)
    h2 = compute_output_hash({"rows": r2.row_metrics, "ml": r2.ml_diagnostics}, decimals=6)
    assert h1 == h2


# I10: no comps, no trades -> Abstain with finite numbers and explicit flag
def test_i10_no_comps_no_trades_abstains_with_finite_numbers() -> None:
    u = BondUniverse(
        bond_id=np.array([0], dtype=np.int64),
        issuer_id=np.array([0], dtype=np.int32),
        sector=np.array([2], dtype=np.int32),
        rating=np.array([3], dtype=np.int32),
        tenor_years=np.array([7.0], dtype=np.float64),
        coupon_pct=np.array([5.5], dtype=np.float64),
    )
    state = EngineState(u, EngineConfig())
    # Case 1: uncalibrated fresh state (no comps, no own trade)
    q_cold = quote(state, u.bond_spec(0), 10.0)
    assert q_cold.abstain is True
    assert q_cold.confidence_tag == "ABSTAIN"
    assert math.isfinite(q_cold.spread_point)
    assert math.isfinite(q_cold.sd_p)
    assert math.isfinite(q_cold.price_point) and q_cold.price_point > 0.0

    # Case 2: calibrated ACI buffer (>=20 scores) but target bond has no comps and no own trade
    for i in range(25):
        state.conformal.observe(
            bucket="illiquid",
            y_spread=150.0 + (i % 7),
            mu_a=150.0,
            sd_p=20.0,
            issued_bounds_by_level={lvl: (120.0, 180.0) for lvl in state.cfg.conformal.levels},
        )
    q_warm = quote(state, u.bond_spec(0), 10.0)
    assert q_warm.abstain is True
    assert q_warm.confidence_tag == "ABSTAIN"
    assert all(
        math.isfinite(v)
        for v in (
            q_warm.spread_lo,
            q_warm.spread_point,
            q_warm.spread_hi,
            q_warm.price_lo,
            q_warm.price_point,
            q_warm.price_hi,
        )
    )


# I11: bounded correction |delta| <= c * sd_p
@given(
    raw_delta=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    sd_p=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    c=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    n_eff=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, max_examples=100)
def test_i11_bounded_ml_correction(
    raw_delta: float, sd_p: float, c: float, n_eff: float
) -> None:
    cfg = ResidualConfig(clip_c=c, shrink_n0=5.0, ood_z_threshold=3.0)
    feats = np.zeros(10, dtype=np.float64)
    t_mean = np.zeros(7, dtype=np.float64)
    t_std = np.ones(7, dtype=np.float64)
    pred = apply_safety_gate(
        raw_delta=raw_delta,
        mu_p=150.0,
        sd_p=sd_p,
        n_eff=n_eff,
        features=feats,
        train_mean=t_mean,
        train_std=t_std,
        cfg=cfg,
        has_model=True,
    )
    assert abs(pred.delta) <= c * sd_p + 1e-12


# I12: rejection equals L2 exactly (OOD, NaN, None model)
def test_i12_rejection_equals_l2_exactly() -> None:
    cfg = ResidualConfig(clip_c=1.5, shrink_n0=5.0, ood_z_threshold=3.0)
    mu_p = 173.456789
    sd_p = 18.25
    t_mean = np.zeros(7, dtype=np.float64)
    t_std = np.ones(7, dtype=np.float64)

    # 1. None model
    feats_ok = np.zeros(10, dtype=np.float64)
    r_none = apply_safety_gate(40.0, mu_p, sd_p, 10.0, feats_ok, t_mean, t_std, cfg, has_model=False)
    assert r_none.rejected and r_none.mu_a == mu_p and r_none.delta == 0.0

    # 2. NaN raw output
    r_nan = apply_safety_gate(
        float("nan"), mu_p, sd_p, 10.0, feats_ok, t_mean, t_std, cfg, has_model=True
    )
    assert r_nan.rejected and r_nan.mu_a == mu_p and r_nan.delta == 0.0

    # 3. OOD on continuous feature (index 4 = tenor_years)
    feats_ood = np.zeros(10, dtype=np.float64)
    feats_ood[4] = 5.0  # z = 5.0 > 3.0
    r_ood = apply_safety_gate(40.0, mu_p, sd_p, 10.0, feats_ood, t_mean, t_std, cfg, has_model=True)
    assert r_ood.rejected and r_ood.reject_reason == "ood"
    assert r_ood.mu_a == mu_p and r_ood.delta == 0.0

    # 4. Categorical rating/sector/bucket outside [0, 3] must NOT trigger OOD
    feats_cat = np.zeros(10, dtype=np.float64)
    feats_cat[3] = 6.0  # CCC rating
    feats_cat[5] = 5.0  # Healthcare sector
    r_cat = apply_safety_gate(10.0, mu_p, sd_p, 5.0, feats_cat, t_mean, t_std, cfg, has_model=True)
    assert not r_cat.rejected
