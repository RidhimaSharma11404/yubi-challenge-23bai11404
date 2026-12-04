"""L2.5 Walk-Forward LightGBM Residual Layer with Clip, Shrink, OOD Gate, and L2 Fallback.

Invariants enforced:
- Point-in-time causality: trains only on snapshots whose trade label `y`
  was observed at `label_ts <= query_t - label_lag_days` (strictly `< query_t`).
- I11 (bounded correction): for any raw model output, `|delta| <= c * sd_p`.
- I12 (rejection equals L2): on OOD continuous features, non-finite inputs/outputs,
  or missing model, returns `mu_p` (L2 output) with exact equality and `delta = 0.0`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np

from src.config import BUCKET_NAMES, ResidualConfig

_DEFAULT_RES_CFG = ResidualConfig()

FEATURE_NAMES: tuple[str, ...] = (
    "n_eff",
    "comps_dispersion",
    "own_age_days",
    "rating",
    "tenor_years",
    "sector",
    "liquidity_bucket",
    "lagged_market_factor",
    "mu_p",
    "sd_p",
)

# Continuous feature indices (integer-coded rating=3, sector=5, liquidity_bucket=6 are EXCLUDED)
CONTINUOUS_FEATURE_INDICES: tuple[int, ...] = (0, 1, 2, 4, 7, 8, 9)
CATEGORICAL_FEATURE_INDICES: tuple[int, ...] = (3, 5, 6)

BUCKET_TO_INT: dict[str, int] = {name: idx for idx, name in enumerate(BUCKET_NAMES)}


@dataclass(frozen=True)
class ResidualPrediction:
    """Output of L2.5 residual correction layer."""

    mu_a: float
    delta: float
    raw_delta: float
    clipped: bool
    rejected: bool
    reject_reason: str  # "", "no_model", "ood", "non_finite", "disabled"
    max_abs_z: float


def build_feature_row(
    n_eff: float,
    comps_dispersion: float,
    own_age_days: float,
    rating: int,
    tenor_years: float,
    sector: int,
    liquidity_bucket: str,
    lagged_market_factor: float,
    mu_p: float,
    sd_p: float,
) -> np.ndarray:
    """Build a single `(10,)` float64 feature vector matching `FEATURE_NAMES`."""
    bucket_code = float(BUCKET_TO_INT[liquidity_bucket])
    return np.array(
        [
            float(n_eff),
            float(comps_dispersion),
            float(own_age_days),
            float(rating),
            float(tenor_years),
            float(sector),
            bucket_code,
            float(lagged_market_factor),
            float(mu_p),
            float(sd_p),
        ],
        dtype=np.float64,
    )


def apply_safety_gate(
    raw_delta: float,
    mu_p: float,
    sd_p: float,
    n_eff: float,
    features: np.ndarray,
    train_mean: np.ndarray | None,
    train_std: np.ndarray | None,
    cfg: ResidualConfig,
    has_model: bool = True,
) -> ResidualPrediction:
    """Apply OOD gate, non-finite check, clip to +/- c * sd_p, and n_eff shrinkage.

    Guarantees exact equality `mu_a == mu_p` on rejection (I12) and
    `abs(delta) <= c * sd_p` on all outputs (I11).
    """
    if not cfg.enabled:
        return ResidualPrediction(
            mu_a=mu_p,
            delta=0.0,
            raw_delta=0.0,
            clipped=False,
            rejected=True,
            reject_reason="disabled",
            max_abs_z=0.0,
        )

    if not has_model or train_mean is None or train_std is None:
        return ResidualPrediction(
            mu_a=mu_p,
            delta=0.0,
            raw_delta=0.0,
            clipped=False,
            rejected=True,
            reject_reason="no_model",
            max_abs_z=0.0,
        )

    if (
        not math.isfinite(raw_delta)
        or not math.isfinite(mu_p)
        or not math.isfinite(sd_p)
        or sd_p < 0.0
        or not math.isfinite(n_eff)
        or not np.all(np.isfinite(features))
    ):
        return ResidualPrediction(
            mu_a=mu_p,
            delta=0.0,
            raw_delta=raw_delta if math.isfinite(raw_delta) else 0.0,
            clipped=False,
            rejected=True,
            reject_reason="non_finite",
            max_abs_z=float("inf"),
        )

    # Continuous-only OOD z-score check (never z-score integer-coded rating/sector/bucket)
    cont_vals = features[list(CONTINUOUS_FEATURE_INDICES)]
    z_scores = np.abs(cont_vals - train_mean) / np.maximum(train_std, 1e-6)
    max_abs_z = float(np.max(z_scores))

    if not math.isfinite(max_abs_z) or max_abs_z > cfg.ood_z_threshold:
        return ResidualPrediction(
            mu_a=mu_p,
            delta=0.0,
            raw_delta=float(raw_delta),
            clipped=False,
            rejected=True,
            reject_reason="ood",
            max_abs_z=max_abs_z,
        )

    bound = max(0.0, cfg.clip_c * sd_p)
    clipped_flag = abs(raw_delta) > bound
    clipped_delta = max(-bound, min(bound, float(raw_delta)))
    shrink = min(1.0, max(0.0, float(n_eff)) / max(cfg.shrink_n0, 1e-9))
    delta = clipped_delta * shrink
    # Final numerical guard ensuring I11 even under float rounding
    if abs(delta) > bound:
        delta = math.copysign(bound, delta)

    return ResidualPrediction(
        mu_a=float(mu_p + delta),
        delta=float(delta),
        raw_delta=float(raw_delta),
        clipped=clipped_flag,
        rejected=False,
        reject_reason="",
        max_abs_z=max_abs_z,
    )


class ResidualModel:
    """Walk-forward deterministic LightGBM residual model with safety envelope."""

    def __init__(self, cfg: ResidualConfig = _DEFAULT_RES_CFG) -> None:
        self.cfg = cfg
        self._booster: lgb.Booster | None = None
        self._sklearn_model: lgb.LGBMRegressor | None = None
        self._train_mean: np.ndarray | None = None
        self._train_std: np.ndarray | None = None
        self.n_train_rows: int = 0
        self.last_refit_day: float = -float("inf")

    @property
    def is_fitted(self) -> bool:
        return self._booster is not None

    def fit(self, X: np.ndarray, residuals: np.ndarray, refit_t: float) -> bool:
        """Fit deterministic single-thread LightGBM on point-in-time snapshots."""
        if not self.cfg.enabled or X.shape[0] < self.cfg.min_train_rows:
            return False

        valid = np.all(np.isfinite(X), axis=1) & np.isfinite(residuals)
        X_clean = X[valid]
        y_clean = residuals[valid]
        if X_clean.shape[0] < self.cfg.min_train_rows:
            return False

        cont = X_clean[:, list(CONTINUOUS_FEATURE_INDICES)]
        self._train_mean = np.mean(cont, axis=0)
        self._train_std = np.maximum(np.std(cont, axis=0), 1e-6)

        model = lgb.LGBMRegressor(
            n_estimators=self.cfg.n_estimators,
            learning_rate=self.cfg.learning_rate,
            num_leaves=self.cfg.num_leaves,
            min_child_samples=self.cfg.min_child_samples,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            random_state=self.cfg.random_state,
            verbose=-1,
        )
        model.fit(
            X_clean,
            y_clean,
            categorical_feature=list(CATEGORICAL_FEATURE_INDICES),
        )
        self._sklearn_model = model
        self._booster = model.booster_
        self.n_train_rows = int(X_clean.shape[0])
        self.last_refit_day = float(refit_t)
        return True

    def predict_single(
        self,
        features: np.ndarray,
        mu_p: float,
        sd_p: float,
        n_eff: float,
    ) -> ResidualPrediction:
        """Predict residual correction for a single bond with full safety gates."""
        if not self.cfg.enabled:
            return apply_safety_gate(
                0.0, mu_p, sd_p, n_eff, features, self._train_mean, self._train_std, self.cfg, False
            )
        if self._booster is None:
            return apply_safety_gate(
                0.0, mu_p, sd_p, n_eff, features, self._train_mean, self._train_std, self.cfg, False
            )
        if not np.all(np.isfinite(features)):
            return apply_safety_gate(
                float("nan"),
                mu_p,
                sd_p,
                n_eff,
                features,
                self._train_mean,
                self._train_std,
                self.cfg,
                True,
            )

        raw = float(self._booster.predict(features.reshape(1, -1))[0])
        return apply_safety_gate(
            raw_delta=raw,
            mu_p=mu_p,
            sd_p=sd_p,
            n_eff=n_eff,
            features=features,
            train_mean=self._train_mean,
            train_std=self._train_std,
            cfg=self.cfg,
            has_model=True,
        )

    def predict_batch(
        self,
        X: np.ndarray,
        mu_p: np.ndarray,
        sd_p: np.ndarray,
        n_eff: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized batch prediction returning `(mu_a, delta, clipped_mask, rejected_mask)`."""
        b = int(X.shape[0])
        if b == 0:
            empty_f = np.empty(0, dtype=np.float64)
            empty_b = np.empty(0, dtype=bool)
            return empty_f, empty_f, empty_b, empty_b

        if (
            not self.cfg.enabled
            or self._booster is None
            or self._train_mean is None
            or self._train_std is None
        ):
            return (
                mu_p.copy(),
                np.zeros(b, dtype=np.float64),
                np.zeros(b, dtype=bool),
                np.ones(b, dtype=bool),
            )

        finite_rows = (
            np.all(np.isfinite(X), axis=1)
            & np.isfinite(mu_p)
            & np.isfinite(sd_p)
            & (sd_p >= 0.0)
            & np.isfinite(n_eff)
        )
        raw_preds = np.zeros(b, dtype=np.float64)
        if np.any(finite_rows):
            raw_preds[finite_rows] = self._booster.predict(X[finite_rows])

        cont = X[:, list(CONTINUOUS_FEATURE_INDICES)]
        z_scores = np.abs(cont - self._train_mean[None, :]) / self._train_std[None, :]
        max_z = np.max(z_scores, axis=1)
        ood_mask = (~np.isfinite(max_z)) | (max_z > self.cfg.ood_z_threshold)
        rejected = (~finite_rows) | (~np.isfinite(raw_preds)) | ood_mask

        bounds = np.maximum(0.0, self.cfg.clip_c * sd_p)
        clipped = (~rejected) & (np.abs(raw_preds) > bounds)
        clipped_delta = np.clip(raw_preds, -bounds, bounds)
        shrink = np.minimum(1.0, np.maximum(0.0, n_eff) / max(self.cfg.shrink_n0, 1e-9))
        delta = np.where(rejected, 0.0, clipped_delta * shrink)
        mu_a = np.where(rejected, mu_p, mu_p + delta)
        return mu_a, delta, clipped, rejected

    def feature_importances(self) -> dict[str, float]:
        """Return gain-normalized feature importances keyed by `FEATURE_NAMES`."""
        if self._booster is None:
            return {name: 0.0 for name in FEATURE_NAMES}
        imp = self._booster.feature_importance(importance_type="gain").astype(np.float64)
        total = float(np.sum(imp))
        if total > 0.0:
            imp = imp / total
        return {name: float(val) for name, val in zip(FEATURE_NAMES, imp, strict=True)}

    def partial_dependence(
        self, X_ref: np.ndarray, feature_name: str, grid_values: np.ndarray
    ) -> np.ndarray:
        """Compute 1D partial dependence of raw LightGBM residual on `feature_name`."""
        if self._booster is None or X_ref.shape[0] == 0:
            return np.zeros_like(grid_values, dtype=np.float64)
        col_idx = FEATURE_NAMES.index(feature_name)
        X_work = X_ref.copy()
        out = np.empty(grid_values.shape[0], dtype=np.float64)
        for i, val in enumerate(grid_values):
            X_work[:, col_idx] = float(val)
            out[i] = float(np.mean(self._booster.predict(X_work)))
        return out
