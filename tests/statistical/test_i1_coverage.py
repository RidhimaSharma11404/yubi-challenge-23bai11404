"""I1: Per-bucket empirical coverage verification (fast 3-seed tier and slow 20-seed tier)."""

from __future__ import annotations

import math

import pytest

from src.config import BUCKET_NAMES, EngineConfig
from src.data.generator import G1Config, generate_g1
from src.evaluate import aggregate_seed_results, evaluate_world


def _check_per_bucket_coverage(seeds: tuple[int, ...], n_bonds: int, n_days: int, tol_floor: float) -> None:
    cfg = EngineConfig()
    results = []
    for s in seeds:
        w = generate_g1(G1Config(n_bonds=n_bonds, n_days=n_days, seed=s))
        results.append(
            evaluate_world(
                w,
                cfg=cfg,
                ml_refit_every_days=20,
                burn_in_days=30,
                run_baselines=False,
            )
        )
    agg = aggregate_seed_results(results)["rows"]["full_hb_ml__aci"]

    for b in BUCKET_NAMES:
        cov90 = agg[b]["cov_90"]["mean"]
        size = agg[b]["n"]["mean"]
        # Tolerance scaled by binomial SE over effective bucket size
        se_est = math.sqrt(0.90 * 0.10 / max(size, 50.0))
        tol = max(tol_floor, 3.0 * se_est)
        print(f"[I1 {len(seeds)} seeds] bucket={b} size={size:.0f} cov90={cov90:.4f} tol=±{tol:.4f}")
        assert size > 100
        assert abs(cov90 - 0.90) <= tol, f"Bucket {b} cov90={cov90:.4f} outside 0.90±{tol:.4f}"


def test_i1_per_bucket_coverage_fast() -> None:
    _check_per_bucket_coverage(seeds=(100, 101, 102), n_bonds=600, n_days=130, tol_floor=0.04)


@pytest.mark.slow
def test_i1_per_bucket_coverage_slow_20_seeds() -> None:
    _check_per_bucket_coverage(
        seeds=tuple(range(100, 120)), n_bonds=1000, n_days=150, tol_floor=0.025
    )
