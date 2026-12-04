"""L3 Mondrian Adaptive Conformal Inference (Gibbs & Candes, 2021).

Design aligned with Section 1.2 & Section 5:
- One score deque per liquidity bucket (`window_size` rolling scores).
- One unclipped `alpha_t` state per `(bucket, nominal_level)` so 80%/90%/95%
  do not interfere.
- Returns `+inf` radius when `len(scores) < min_scores_for_finite` or `alpha_t <= 0`.
- Returns `min(scores)` radius when `alpha_t >= 1`.
- Evaluates miscoverage against the interval that was ACTUALLY issued, then
  updates `alpha_t` and appends the nonconformity score strictly afterwards.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.config import BUCKET_NAMES, ConformalConfig

_DEFAULT_CONF_CFG = ConformalConfig()


def conformal_quantile(
    scores: np.ndarray | list[float] | deque[float],
    alpha_t: float,
    min_scores: int = 20,
    *,
    pre_sorted: np.ndarray | None = None,
) -> float:
    """Compute finite-sample conformal quantile from nonconformity scores.

    Matches Gibbs & Candes (2021) edge behavior:
    - `len(scores) < min_scores` -> `+inf`
    - `alpha_t <= 0` -> `+inf`
    - `alpha_t >= 1` -> smallest score (`min(scores)`)
    - `0 < alpha_t < 1` -> `sorted_scores[k - 1]` where
      `k = min(n, max(1, ceil((n + 1) * (1 - alpha_t))))`
    """
    n = len(scores) if pre_sorted is None else int(pre_sorted.shape[0])
    if n < min_scores or alpha_t <= 0.0:
        return float("inf")

    sorted_scores = (
        pre_sorted if pre_sorted is not None else np.sort(np.asarray(scores, dtype=np.float64))
    )
    if alpha_t >= 1.0:
        return float(sorted_scores[0])

    k = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha_t))))
    return float(sorted_scores[k - 1])


@dataclass
class LevelACIState:
    """Per-(bucket, nominal_level) unclipped ACI state."""

    nominal_level: float
    alpha_t: float
    n_updates: int = 0
    recent_misses: deque[int] = field(default_factory=lambda: deque(maxlen=100))

    @property
    def nominal_alpha(self) -> float:
        return 1.0 - self.nominal_level

    @property
    def rolling_coverage(self) -> float | None:
        if not self.recent_misses:
            return None
        return 1.0 - (sum(self.recent_misses) / len(self.recent_misses))


@dataclass
class BucketConformalState:
    """Per-bucket shared score buffer + independent per-level ACI states."""

    bucket: str
    scores: deque[float]
    levels: dict[float, LevelACIState]
    _sorted_cache: np.ndarray | None = field(default=None, repr=False)

    def sorted_scores(self) -> np.ndarray:
        """Return cached sorted scores array (rebuilt only after score buffer mutation)."""
        if self._sorted_cache is None:
            self._sorted_cache = np.sort(np.asarray(self.scores, dtype=np.float64))
        return self._sorted_cache

    def append_score(self, score: float) -> None:
        self.scores.append(score)
        self._sorted_cache = None


class MondrianACI:
    """Mondrian Adaptive Conformal Inference grouped by observable liquidity bucket."""

    def __init__(self, cfg: ConformalConfig = _DEFAULT_CONF_CFG) -> None:
        self.cfg = cfg
        self.buckets: dict[str, BucketConformalState] = {}
        for b_name in BUCKET_NAMES:
            self.buckets[b_name] = BucketConformalState(
                bucket=b_name,
                scores=deque(maxlen=cfg.window_size),
                levels={
                    lvl: LevelACIState(nominal_level=lvl, alpha_t=1.0 - lvl)
                    for lvl in cfg.levels
                },
            )

    def get_radius_multiplier(self, bucket: str, level: float | None = None) -> float:
        """Pure read-only quantile multiplier `q_t` for `(bucket, level)`."""
        lvl = self.cfg.headline_level if level is None else level
        b_state = self.buckets[bucket]
        l_state = b_state.levels[lvl]
        return conformal_quantile(
            scores=b_state.scores,
            alpha_t=l_state.alpha_t,
            min_scores=self.cfg.min_scores_for_finite,
            pre_sorted=b_state.sorted_scores() if len(b_state.scores) >= self.cfg.min_scores_for_finite else None,
        )

    def predict_spread_bounds(
        self,
        bucket: str,
        mu_a: float,
        sd_p: float,
        level: float | None = None,
    ) -> tuple[float, float, float]:
        """Return `(spread_lo, spread_hi, q_mult)` purely from current state."""
        q_mult = self.get_radius_multiplier(bucket, level)
        if math.isinf(q_mult):
            return -float("inf"), float("inf"), q_mult
        scale = max(float(sd_p), self.cfg.score_scale_floor)
        half_width = q_mult * scale
        return float(mu_a - half_width), float(mu_a + half_width), float(q_mult)

    def observe(
        self,
        bucket: str,
        y_spread: float,
        mu_a: float,
        sd_p: float,
        issued_bounds_by_level: dict[float, tuple[float, float]],
    ) -> None:
        """Score issued intervals against `y_spread`, update `alpha_t`, then append score."""
        if not (math.isfinite(y_spread) and math.isfinite(mu_a) and math.isfinite(sd_p)):
            return

        b_state = self.buckets[bucket]
        was_calibrated = len(b_state.scores) >= self.cfg.min_scores_for_finite

        for lvl, l_state in b_state.levels.items():
            lo, hi = issued_bounds_by_level[lvl]
            err = 0.0 if (lo <= y_spread <= hi) else 1.0
            if was_calibrated:
                l_state.alpha_t = l_state.alpha_t + self.cfg.eta * (l_state.nominal_alpha - err)
                l_state.n_updates += 1
                l_state.recent_misses.append(int(err))

        scale = max(float(sd_p), self.cfg.score_scale_floor)
        score = abs(float(y_spread) - float(mu_a)) / scale
        b_state.append_score(float(score))
