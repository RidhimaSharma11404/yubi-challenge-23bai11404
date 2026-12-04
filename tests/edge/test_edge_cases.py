"""Edge-case suite: NaN inputs, no comps, empty cell, extreme tenor, single bond."""

from __future__ import annotations

import math

import numpy as np

from src.config import EngineConfig
from src.data.world import BondUniverse, TradeEvent
from src.engine import EngineState, observe, quote
from src.residual import apply_safety_gate


def test_edge_single_bond_universe_and_extreme_tenor() -> None:
    u = BondUniverse(
        bond_id=np.array([42], dtype=np.int64),
        issuer_id=np.array([1], dtype=np.int32),
        sector=np.array([4], dtype=np.int32),
        rating=np.array([6], dtype=np.int32),
        tenor_years=np.array([0.05], dtype=np.float64),
        coupon_pct=np.array([0.0], dtype=np.float64),
    )
    state = EngineState(u, EngineConfig())
    # Quote with zero trades (empty cell, no comps, no own trade, 0.05y extreme short tenor)
    q0 = quote(state, u.bond_spec(0), 1.0)
    assert q0.abstain is True
    assert math.isfinite(q0.spread_point)
    assert math.isfinite(q0.price_point) and q0.price_point > 0.0

    # Observe a trade and quote again (still no comps, but has own trade)
    observe(state, TradeEvent(0, 42, 1.0, 420.0), issued_quote=q0)
    q1 = quote(state, u.bond_spec(0), 5.0)
    assert q1.abstain is False
    assert q1.comp_bond_ids.size == 0
    assert math.isfinite(q1.spread_point)
    assert math.isfinite(q1.price_point) and q1.price_point > 0.0

    # Extreme long tenor (100y)
    u_long = BondUniverse(
        bond_id=np.array([99], dtype=np.int64),
        issuer_id=np.array([2], dtype=np.int32),
        sector=np.array([0], dtype=np.int32),
        rating=np.array([0], dtype=np.int32),
        tenor_years=np.array([100.0], dtype=np.float64),
        coupon_pct=np.array([6.0], dtype=np.float64),
    )
    st_long = EngineState(u_long, EngineConfig())
    ql = quote(st_long, u_long.bond_spec(0), 1.0)
    assert math.isfinite(ql.price_point) and ql.price_point > 0.0


def test_edge_nan_feature_triggers_clean_l2_fallback() -> None:
    cfg = EngineConfig().residual
    feats = np.zeros(10, dtype=np.float64)
    feats[1] = float("nan")  # NaN comps dispersion
    res = apply_safety_gate(
        raw_delta=15.0,
        mu_p=142.5,
        sd_p=12.0,
        n_eff=5.0,
        features=feats,
        train_mean=np.zeros(7),
        train_std=np.ones(7),
        cfg=cfg,
        has_model=True,
    )
    assert res.rejected is True
    assert res.reject_reason == "non_finite"
    assert res.mu_a == 142.5
    assert res.delta == 0.0
