"""Baseline point & interval estimators for FairMark-HB ablation and benchmarking.

Implements:
- `NaiveBandTracker`: global residual SD * z_{alpha/2} symmetric interval.
- `StaticConformalTracker`: split conformal calibrated once on the burn-in window
  (frozen calibration scores & fixed nominal quantile; never adapts after shocks).
- `LGBMCQRBaseline`: LightGBM quantile regression + Conformalized Quantile Regression
  (Romano et al., 2019) using the exact same tree/tuning budget as L2.5.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
from scipy.stats import norm

from src.config import BUCKET_NAMES, ConformalConfig, ResidualConfig
from src.conformal import conformal_quantile
from src.residual import CATEGORICAL_FEATURE_INDICES

_DEFAULT_RES_CFG = ResidualConfig()
_DEFAULT_CONF_CFG = ConformalConfig()


@dataclass
class NaiveBandTracker:
    """Global residual SD baseline (defined explicitly on past residuals of the point engine)."""

    levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    min_obs: int = 20
    n_obs: int = 0
    sum_sq: float = 0.0
    sum_err: float = 0.0
    _z_map: dict[float, float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self._z_map:
            self._z_map = {lvl: float(norm.ppf(0.5 + 0.5 * lvl)) for lvl in self.levels}

    def predict_bounds(
        self, point: float, level: float
    ) -> tuple[float, float]:
        if self.n_obs < self.min_obs or not math.isfinite(point):
            return -float("inf"), float("inf")
        mean_e = self.sum_err / self.n_obs
        var = max(1.0, (self.sum_sq / self.n_obs) - mean_e * mean_e)
        sigma = math.sqrt(var)
        z = self._z_map.get(level)
        if z is None:
            z = float(norm.ppf(0.5 + 0.5 * level))
            self._z_map[level] = z
        hw = z * sigma
        return float(point - hw), float(point + hw)

    def observe(self, y: float, point: float) -> None:
        if not (math.isfinite(y) and math.isfinite(point)):
            return
        err = y - point
        self.n_obs += 1
        self.sum_err += err
        self.sum_sq += err * err


@dataclass
class StaticConformalTracker:
    """Mondrian static split conformal calibrated on burn-in scores only."""

    cfg: ConformalConfig = _DEFAULT_CONF_CFG
    frozen: bool = False
    cal_scores: dict[str, deque[float]] = field(default_factory=dict)
    _frozen_q: dict[tuple[str, float], float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.cal_scores:
            self.cal_scores = {
                b: deque(maxlen=self.cfg.window_size) for b in BUCKET_NAMES
            }

    def freeze_calibration(self) -> None:
        """Lock calibration buffer at end of burn-in (no post-shock adaptation)."""
        self.frozen = True
        self._frozen_q = {}
        for b, scores in self.cal_scores.items():
            for lvl in self.cfg.levels:
                self._frozen_q[(b, lvl)] = conformal_quantile(
                    scores=scores,
                    alpha_t=1.0 - lvl,
                    min_scores=self.cfg.min_scores_for_finite,
                )

    def predict_bounds(
        self, bucket: str, point: float, scale_sd: float, level: float
    ) -> tuple[float, float]:
        if self.frozen and (bucket, level) in self._frozen_q:
            q_mult = self._frozen_q[(bucket, level)]
        else:
            scores = self.cal_scores[bucket]
            q_mult = conformal_quantile(
                scores=scores,
                alpha_t=1.0 - level,
                min_scores=self.cfg.min_scores_for_finite,
            )
        if math.isinf(q_mult) or not math.isfinite(point):
            return -float("inf"), float("inf")
        scale = max(float(scale_sd), self.cfg.score_scale_floor)
        hw = q_mult * scale
        return float(point - hw), float(point + hw)

    def observe(self, bucket: str, y: float, point: float, scale_sd: float) -> None:
        if self.frozen or not (math.isfinite(y) and math.isfinite(point) and math.isfinite(scale_sd)):
            return
        scale = max(float(scale_sd), self.cfg.score_scale_floor)
        self.cal_scores[bucket].append(abs(float(y) - float(point)) / scale)


@dataclass
class CQRRow:
    """Resolved snapshot for walk-forward LightGBM + CQR training."""

    features: np.ndarray
    y_spread: float
    label_t: float


class LGBMCQRBaseline:
    """LightGBM Quantile Regression + CQR baseline with identical LightGBM tree budget."""

    def __init__(
        self,
        res_cfg: ResidualConfig = _DEFAULT_RES_CFG,
        conf_cfg: ConformalConfig = _DEFAULT_CONF_CFG,
    ) -> None:
        self.res_cfg = res_cfg
        self.conf_cfg = conf_cfg
        self.rows: list[CQRRow] = []
        self._median_model: lgb.Booster | None = None
        # Map nominal level -> (lo_booster, hi_booster, cal_q)
        self._quantile_models: dict[float, tuple[lgb.Booster, lgb.Booster, float]] = {}

    @property
    def is_fitted(self) -> bool:
        return self._median_model is not None and len(self._quantile_models) == len(
            self.conf_cfg.levels
        )

    def add_row(self, features: np.ndarray, y_spread: float, label_t: float) -> None:
        if np.all(np.isfinite(features)) and math.isfinite(y_spread):
            self.rows.append(CQRRow(features=features, y_spread=float(y_spread), label_t=float(label_t)))

    def _fit_quantile_booster(self, X: np.ndarray, y: np.ndarray, alpha_q: float) -> lgb.Booster:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha_q,
            n_estimators=self.res_cfg.n_estimators,
            learning_rate=self.res_cfg.learning_rate,
            num_leaves=self.res_cfg.num_leaves,
            min_child_samples=self.res_cfg.min_child_samples,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            random_state=self.res_cfg.random_state,
            verbose=-1,
        )
        model.fit(X, y, categorical_feature=list(CATEGORICAL_FEATURE_INDICES))
        return model.booster_

    def refit(self, current_t: float) -> bool:
        """Walk-forward fit on strictly lagged rows using 70/30 proper train/cal split."""
        cutoff = current_t - float(self.res_cfg.label_lag_days)
        eligible = [r for r in self.rows if r.label_t <= cutoff and r.label_t < current_t]
        if len(eligible) < max(self.res_cfg.min_train_rows, 150):
            return False
        if len(eligible) > 1500:
            eligible = eligible[-1500:]

        X = np.vstack([r.features for r in eligible])
        y = np.array([r.y_spread for r in eligible], dtype=np.float64)

        split = int(0.70 * len(eligible))
        X_tr, y_tr = X[:split], y[:split]
        X_cal, y_cal = X[split:], y[split:]
        if X_cal.shape[0] < self.conf_cfg.min_scores_for_finite:
            return False

        self._median_model = self._fit_quantile_booster(X_tr, y_tr, 0.50)
        new_q_models: dict[float, tuple[lgb.Booster, lgb.Booster, float]] = {}

        for lvl in self.conf_cfg.levels:
            alpha = 1.0 - lvl
            b_lo = self._fit_quantile_booster(X_tr, y_tr, 0.5 * alpha)
            b_hi = self._fit_quantile_booster(X_tr, y_tr, 1.0 - 0.5 * alpha)
            pred_lo = b_lo.predict(X_cal)
            pred_hi = b_hi.predict(X_cal)
            # CQR signed nonconformity score: max(q_lo - y, y - q_hi)
            cqr_scores = np.maximum(pred_lo - y_cal, y_cal - pred_hi)
            n_cal = cqr_scores.shape[0]
            k = min(n_cal, max(1, math.ceil((n_cal + 1) * lvl)))
            q_cal = float(np.sort(cqr_scores)[k - 1])
            new_q_models[lvl] = (b_lo, b_hi, q_cal)

        self._quantile_models = new_q_models
        return True

    def predict(
        self, features: np.ndarray, fallback_point: float
    ) -> tuple[float, dict[float, tuple[float, float]]]:
        """Predict median spread and CQR intervals for all nominal levels."""
        if not self.is_fitted or not np.all(np.isfinite(features)):
            inf_bounds = {lvl: (-float("inf"), float("inf")) for lvl in self.conf_cfg.levels}
            return float(fallback_point), inf_bounds

        assert self._median_model is not None
        x_row = features.reshape(1, -1)
        med = float(self._median_model.predict(x_row)[0])
        bounds: dict[float, tuple[float, float]] = {}
        for lvl, (b_lo, b_hi, q_cal) in self._quantile_models.items():
            q_lo = float(b_lo.predict(x_row)[0]) - q_cal
            q_hi = float(b_hi.predict(x_row)[0]) + q_cal
            if q_lo > q_hi:
                mid = 0.5 * (q_lo + q_hi)
                q_lo, q_hi = mid, mid
            bounds[lvl] = (q_lo, q_hi)
        return med, bounds

    def predict_batch(
        self, X: np.ndarray, fallback_points: np.ndarray
    ) -> tuple[np.ndarray, dict[float, tuple[np.ndarray, np.ndarray]]]:
        """Vectorized batch prediction returning `(median_arr, {lvl: (lo_arr, hi_arr)})`."""
        b = int(X.shape[0])
        if b == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, {lvl: (empty, empty) for lvl in self.conf_cfg.levels}

        if not self.is_fitted:
            inf_lo = np.full(b, -float("inf"), dtype=np.float64)
            inf_hi = np.full(b, float("inf"), dtype=np.float64)
            return fallback_points.copy(), {lvl: (inf_lo, inf_hi) for lvl in self.conf_cfg.levels}

        assert self._median_model is not None
        valid = np.all(np.isfinite(X), axis=1)
        med = fallback_points.copy()
        if np.any(valid):
            med[valid] = self._median_model.predict(X[valid])

        bounds: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        for lvl, (b_lo, b_hi, q_cal) in self._quantile_models.items():
            lo_arr = np.full(b, -float("inf"), dtype=np.float64)
            hi_arr = np.full(b, float("inf"), dtype=np.float64)
            if np.any(valid):
                q_lo = np.asarray(b_lo.predict(X[valid]), dtype=np.float64) - q_cal
                q_hi = np.asarray(b_hi.predict(X[valid]), dtype=np.float64) + q_cal
                swap = q_lo > q_hi
                if np.any(swap):
                    mid = 0.5 * (q_lo[swap] + q_hi[swap])
                    q_lo[swap] = mid
                    q_hi[swap] = mid
                lo_arr[valid] = q_lo
                hi_arr[valid] = q_hi
            bounds[lvl] = (lo_arr, hi_arr)
        return med, bounds
