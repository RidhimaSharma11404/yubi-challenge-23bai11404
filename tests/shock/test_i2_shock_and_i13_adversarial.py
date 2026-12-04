"""I2 shock recovery (+150 bps regime shift) and I13 corrupted-ML stress tests."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from src.config import EngineConfig, ResidualConfig
from src.data.generator import G1Config, generate_g1
from src.data.generator_g2 import G2Config, generate_g2
from src.evaluate import evaluate_world, run_shock_experiment
from src.residual import ResidualModel


def test_step_shock_immediate_and_no_shock_unchanged() -> None:
    # (a) True immediate step on days shock_day..shock_day+3 for both G1 and G2
    w1_base = generate_g1(G1Config(n_bonds=200, n_days=100, seed=100, shock_day=None, shock_bps=0.0))
    w1_zero = generate_g1(G1Config(n_bonds=200, n_days=100, seed=100, shock_day=50, shock_bps=0.0))
    w1_step = generate_g1(G1Config(n_bonds=200, n_days=100, seed=100, shock_day=50, shock_bps=150.0))
    diff1 = float(
        np.mean(w1_step.truth.market_factor_by_day[50:54] - w1_base.truth.market_factor_by_day[50:54])
    )
    assert abs(diff1 - 150.0) <= 10.0

    w2_base = generate_g2(G2Config(n_bonds=200, n_days=100, seed=100, shock_day=None, shock_bps=0.0))
    w2_zero = generate_g2(G2Config(n_bonds=200, n_days=100, seed=100, shock_day=50, shock_bps=0.0))
    w2_step = generate_g2(G2Config(n_bonds=200, n_days=100, seed=100, shock_day=50, shock_bps=150.0))
    diff2 = float(
        np.mean(w2_step.truth.market_factor_by_day[50:54] - w2_base.truth.market_factor_by_day[50:54])
    )
    assert abs(diff2 - 150.0) <= 10.0

    # (b) Platform-independent structural invariants:
    # shock_day=None equals shock_bps=0.0, and pre-shock market factor is identical to no-shock
    for w_none, w_zero, w_shock in ((w1_base, w1_zero, w1_step), (w2_base, w2_zero, w2_step)):
        assert np.array_equal(w_none.trades.spread_bps, w_zero.trades.spread_bps)
        assert np.array_equal(w_none.trades.timestamp, w_zero.trades.timestamp)
        assert np.array_equal(w_none.trades.bond_id, w_zero.trades.bond_id)
        assert np.array_equal(w_none.truth.market_factor_by_day, w_zero.truth.market_factor_by_day)
        assert np.array_equal(
            w_none.truth.market_factor_by_day[:50], w_shock.truth.market_factor_by_day[:50]
        )


def test_i2_shock_recovery_fast() -> None:
    res = run_shock_experiment(
        cfg=EngineConfig(),
        seeds=(100, 101, 102),
        n_bonds=600,
        n_days=150,
        shock_day=75,
        shock_bps=150.0,
        rolling_window=200,
        tolerance_pts=0.04,
    )
    print(
        f"[I2] aci_trades={res['aci_trades_to_recover']}, "
        f"static_trades={res['static_trades_to_recover']}, "
        f"static_min_roll={res['static_min_roll_cov']:.4f}, "
        f"aci_lr={res['aci_long_run_cov']:.4f}±{res['aci_long_run_ci95']:.4f}, "
        f"static_lr={res['static_long_run_cov']:.4f}±{res['static_long_run_ci95']:.4f}"
    )
    assert math.isfinite(res["aci_trades_to_recover"])
    assert res["aci_trades_to_recover"] < res["static_trades_to_recover"]
    assert res["static_min_roll_cov"] < 0.80
    assert abs(res["aci_long_run_cov"] - 0.90) <= 0.04


class _CorruptedBooster:
    """Adversarial booster emitting wild random and extreme residuals."""

    def __init__(self, seed: int = 999) -> None:
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def predict(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        # Deterministic hash-seeded wild corruption (+/- 400 bps)
        vals = self._rng.choice([-400.0, 400.0], size=n) + self._rng.normal(0.0, 80.0, size=n)
        return vals.astype(np.float64)

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        return np.ones(10, dtype=np.float64)


def _run_corrupted_ml_variant(disable_clipping: bool) -> float:
    base_cfg = EngineConfig()
    res_cfg = (
        ResidualConfig(clip_c=1e6, shrink_n0=1e-6, ood_z_threshold=1e6)
        if disable_clipping
        else base_cfg.residual
    )
    cfg = replace(base_cfg, residual=res_cfg)
    world = generate_g1(G1Config(n_bonds=600, n_days=140, seed=100))

    # Monkeypatch ResidualModel.fit cleanly within test scope to inject corrupted predictions
    orig_fit = ResidualModel.fit

    def _corrupt_fit(self: ResidualModel, X: np.ndarray, residuals: np.ndarray, refit_t: float) -> bool:
        self._train_mean = np.zeros(7, dtype=np.float64)
        self._train_std = np.ones(7, dtype=np.float64)
        self._booster = _CorruptedBooster(seed=int(refit_t) + 77)  # type: ignore[assignment]
        self.n_train_rows = int(X.shape[0])
        self.last_refit_day = float(refit_t)
        return True

    ResidualModel.fit = _corrupt_fit  # type: ignore[method-assign]
    try:
        eval_res = evaluate_world(
            world, cfg=cfg, ml_refit_every_days=20, burn_in_days=30, run_baselines=False
        )
    finally:
        ResidualModel.fit = orig_fit  # type: ignore[method-assign]

    return float(eval_res.row_metrics["full_hb_ml__aci"]["overall"]["cov_90"])


@pytest.mark.slow
def test_i13_corrupted_ml_with_and_without_clipping() -> None:
    cov_clipped = _run_corrupted_ml_variant(disable_clipping=False)
    cov_unclipped = _run_corrupted_ml_variant(disable_clipping=True)
    print(f"[I13] cov_clipped={cov_clipped:.4f}, cov_unclipped={cov_unclipped:.4f}")
    assert abs(cov_clipped - 0.90) <= 0.04
    assert abs(cov_unclipped - 0.90) <= 0.05
