"""Frozen configuration dataclasses for FairMark-HB.

All constants, seeds, thresholds, and run profiles live here so every run
is reproducible and hashed into the run manifest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

DayCount = Literal["ACT/365", "ACT/360", "30/360"]
BucketName = Literal["liquid", "semi_liquid", "illiquid"]
BUCKET_NAMES: tuple[BucketName, ...] = ("liquid", "semi_liquid", "illiquid")
SECTOR_NAMES: tuple[str, ...] = (
    "Financials",
    "Industrials",
    "Energy",
    "Utilities",
    "Technology",
    "Healthcare",
)
RATING_NAMES: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")


@dataclass(frozen=True)
class ProfileConfig:
    """Execution profile controlling universe size, horizon, seeds, and refit cadence."""

    name: str
    n_bonds: int
    n_days: int
    seeds: tuple[int, ...]
    ml_refit_every_days: int
    burn_in_days: int = 30


RUN_PROFILE = ProfileConfig(
    name="run",
    n_bonds=850,
    n_days=140,
    seeds=(100, 101, 102),
    ml_refit_every_days=25,
    burn_in_days=30,
)

FULL_PROFILE = ProfileConfig(
    name="full",
    n_bonds=5000,
    n_days=250,
    seeds=tuple(range(100, 120)),
    ml_refit_every_days=5,
    burn_in_days=30,
)

TUNING_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class BucketConfig:
    """Observable-only liquidity bucketing thresholds."""

    lookback_days: int = 30
    liquid_min_trades: int = 10
    liquid_max_age_days: float = 5.0
    semi_liquid_min_trades: int = 3


@dataclass(frozen=True)
class CompsConfig:
    """L1 Comparable bonds kernel & top-k configuration."""

    top_k: int = 15
    chunk_size: int = 512
    max_comp_age_days: float = 60.0
    tenor_scale: float = 3.0
    rating_scale: float = 1.5
    sector_penalty: float = 2.0
    coupon_scale: float = 2.5
    distance_bandwidth: float = 1.5
    freshness_half_life_days: float = 15.0
    var_floor: float = 1.0
    n_eff_floor: float = 1e-9


@dataclass(frozen=True)
class HierarchyConfig:
    """L2 Hierarchical Bayesian Normal-Normal shrinkage configuration."""

    hyper_mean_bps: float = 150.0
    hyper_sd_bps: float = 80.0
    cell_shrinkage_m: float = 10.0
    own_trade_sigma0_bps: float = 8.0
    own_trade_gamma_bps2_per_day: float = 12.0
    max_own_age_days: float = 180.0
    var_floor: float = 1.0


@dataclass(frozen=True)
class ResidualConfig:
    """L2.5 Walk-forward LightGBM residual layer & safety gate configuration."""

    enabled: bool = True
    label_lag_days: int = 1
    min_train_rows: int = 100
    n_estimators: int = 200
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 50
    random_state: int = 42
    # Frozen hyperparameters tuned on seeds 0..4 only (never tuned on G2)
    clip_c: float = 1.5
    shrink_n0: float = 5.0
    ood_z_threshold: float = 3.0


@dataclass(frozen=True)
class ConformalConfig:
    """L3 Adaptive Conformal Inference (ACI) configuration."""

    levels: tuple[float, ...] = (0.80, 0.90, 0.95)
    headline_level: float = 0.90
    eta: float = 0.02
    window_size: int = 250
    min_scores_for_finite: int = 20
    score_scale_floor: float = 1.0
    keep_alpha_unclipped: bool = True


@dataclass(frozen=True)
class PricingConfig:
    """Deterministic cash-flow discounting & benchmark curve parameters."""

    face_value: float = 100.0
    coupon_freq: int = 2
    default_day_count: DayCount = "ACT/365"
    # Piecewise linear benchmark zero curve (tenor_years -> continuous rate in decimal)
    curve_tenors: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0)
    curve_rates: tuple[float, ...] = (0.042, 0.043, 0.044, 0.046, 0.049, 0.051, 0.052)


@dataclass(frozen=True)
class TagConfig:
    """Audit tag percentile thresholds calibrated strictly on calibration window."""

    high_conf_sd_pct: float = 33.0
    low_conf_sd_pct: float = 67.0
    default_high_sd_bps: float = 18.0
    default_low_sd_bps: float = 35.0


@dataclass(frozen=True)
class PrintGuardConfig:
    """Optional causal outlier guard against spoofed or manipulative trade prints."""

    enabled: bool = False
    min_conformal_scores: int = 20
    sd_multiplier: float = 6.0
    min_abs_deviation_bps: float = 250.0


@dataclass(frozen=True)
class EngineConfig:
    """Master configuration bundling all layer configs."""

    buckets: BucketConfig = BucketConfig()
    comps: CompsConfig = CompsConfig()
    hierarchy: HierarchyConfig = HierarchyConfig()
    residual: ResidualConfig = ResidualConfig()
    conformal: ConformalConfig = ConformalConfig()
    pricing: PricingConfig = PricingConfig()
    tags: TagConfig = TagConfig()
    print_guard: PrintGuardConfig = PrintGuardConfig()

    def config_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of the configuration."""
        data = asdict(self)
        if not self.print_guard.enabled:
            data.pop("print_guard", None)
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
