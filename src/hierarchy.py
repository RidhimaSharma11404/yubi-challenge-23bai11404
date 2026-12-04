"""L2 Hierarchical Bayesian Normal-Normal Shrinkage & Fusion.

Combines:
1. Empirical-Bayes `(sector, rating)` cell prior shrunk toward the global prior
   (empty cells return the global prior with exact equality: invariant I7).
2. L1 comparable-bond evidence weighted by `n_eff / var_comps`.
3. Own-trade anchor with age-decaying precision `1 / (sigma0^2 + gamma * age)`.

Guaranteed invariants by construction:
- I5: `posterior_sd <= prior_sd`
- I6: `posterior_sd` is non-decreasing in own-trade `age`
- I7: empty `(sector, rating)` cell returns `(global_mean, global_var)` exactly
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.config import HierarchyConfig

_DEFAULT_HIER_CFG = HierarchyConfig()


@dataclass
class HierarchyStats:
    """Incremental sufficient statistics updated solely via `observe`."""

    n_total: int = 0
    sum_total: float = 0.0
    sumsq_total: float = 0.0
    cell_n: dict[tuple[int, int], int] = field(default_factory=dict)
    cell_sum: dict[tuple[int, int], float] = field(default_factory=dict)
    cell_sumsq: dict[tuple[int, int], float] = field(default_factory=dict)

    def update(self, sector: int, rating: int, spread_bps: float) -> None:
        """Record one observed trade spread into global and cell sufficient stats."""
        if not math.isfinite(spread_bps):
            return
        self.n_total += 1
        self.sum_total += spread_bps
        self.sumsq_total += spread_bps * spread_bps

        key = (int(sector), int(rating))
        self.cell_n[key] = self.cell_n.get(key, 0) + 1
        self.cell_sum[key] = self.cell_sum.get(key, 0.0) + spread_bps
        self.cell_sumsq[key] = self.cell_sumsq.get(key, 0.0) + spread_bps * spread_bps

    def global_prior(self, cfg: HierarchyConfig = _DEFAULT_HIER_CFG) -> tuple[float, float]:
        """Return `(global_mean, global_var)` from strictly past data."""
        hyper_var = max(cfg.hyper_sd_bps * cfg.hyper_sd_bps, cfg.var_floor)
        if self.n_total == 0:
            return cfg.hyper_mean_bps, hyper_var

        emp_mean = self.sum_total / self.n_total
        w = self.n_total / (self.n_total + 5.0)
        mu_g = w * emp_mean + (1.0 - w) * cfg.hyper_mean_bps

        if self.n_total >= 2:
            raw_var = max(0.0, self.sumsq_total / self.n_total - emp_mean * emp_mean)
            var_g = max(w * raw_var + (1.0 - w) * hyper_var, cfg.var_floor)
        else:
            var_g = hyper_var
        return float(mu_g), float(var_g)

    def cell_prior(
        self, sector: int, rating: int, cfg: HierarchyConfig = _DEFAULT_HIER_CFG
    ) -> tuple[float, float]:
        """Return `(cell_mean, cell_var)` shrunk toward global prior.

        Invariant I7: if the `(sector, rating)` cell has 0 past observations,
        returns `(global_mean, global_var)` with exact equality.
        """
        mu_g, var_g = self.global_prior(cfg)
        key = (int(sector), int(rating))
        n_c = self.cell_n.get(key, 0)
        if n_c == 0:
            return mu_g, var_g

        c_mean_emp = self.cell_sum[key] / n_c
        w_c = n_c / (n_c + cfg.cell_shrinkage_m)
        mu_c = w_c * c_mean_emp + (1.0 - w_c) * mu_g

        if n_c >= 2:
            raw_c_var = max(0.0, self.cell_sumsq[key] / n_c - c_mean_emp * c_mean_emp)
            var_c = max(w_c * raw_c_var + (1.0 - w_c) * var_g, cfg.var_floor)
        else:
            var_c = var_g
        return float(mu_c), float(var_c)


@dataclass(frozen=True)
class HierarchyResult:
    """Output of L2 Bayesian fusion."""

    prior_mean: float
    prior_sd: float
    mu_p: float
    sd_p: float
    used_own_trade: bool
    used_comps: bool


def fuse_posterior(
    prior_mean: float,
    prior_var: float,
    mu_comps: float,
    var_comps: float,
    n_eff: float,
    own_spread: float | None,
    own_age_days: float | None,
    cfg: HierarchyConfig = _DEFAULT_HIER_CFG,
) -> HierarchyResult:
    """Normal-Normal conjugate fusion of cell prior, L1 comps, and own-trade anchor."""
    prior_var_safe = max(float(prior_var), cfg.var_floor)
    prior_sd = math.sqrt(prior_var_safe)
    tau_0 = 1.0 / prior_var_safe

    used_comps = (
        n_eff > 0.0
        and math.isfinite(mu_comps)
        and math.isfinite(var_comps)
        and var_comps > 0.0
    )
    if used_comps:
        tau_comps = float(n_eff) / max(float(var_comps), cfg.var_floor)
        mu_c = float(mu_comps)
    else:
        tau_comps = 0.0
        mu_c = 0.0

    used_own = (
        own_spread is not None
        and own_age_days is not None
        and math.isfinite(own_spread)
        and math.isfinite(own_age_days)
        and 0.0 < own_age_days <= cfg.max_own_age_days
    )
    if used_own:
        assert own_age_days is not None and own_spread is not None
        var_own = max(
            cfg.own_trade_sigma0_bps * cfg.own_trade_sigma0_bps
            + cfg.own_trade_gamma_bps2_per_day * float(own_age_days),
            cfg.var_floor,
        )
        tau_own = 1.0 / var_own
        mu_o = float(own_spread)
    else:
        tau_own = 0.0
        mu_o = 0.0

    tau_post = tau_0 + tau_comps + tau_own
    var_post = 1.0 / max(tau_post, 1e-12)
    # Clamp tiny floating-point overshoot so I5 (sd_p <= prior_sd) holds strictly
    if var_post > prior_var_safe:
        var_post = prior_var_safe
    mu_post = (tau_0 * float(prior_mean) + tau_comps * mu_c + tau_own * mu_o) / max(
        tau_post, 1e-12
    )
    sd_post = math.sqrt(var_post)

    return HierarchyResult(
        prior_mean=float(prior_mean),
        prior_sd=prior_sd,
        mu_p=float(mu_post),
        sd_p=float(sd_post),
        used_own_trade=used_own,
        used_comps=used_comps,
    )
