"""Independent Synthetic Market Generator G2 (heavy-tailed regime-switching DGP).

Intentionally shares NO code helpers with G1 and uses different structural forms,
Student-t heavy-tailed observation noise, and Markov regime-switching volatility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import RATING_NAMES, SECTOR_NAMES, DayCount
from src.data.world import BondUniverse, LatentTruth, SyntheticWorld, TradeTape


@dataclass(frozen=True)
class G2Config:
    """Parameters for independent heavy-tailed generator G2."""

    n_bonds: int = 1000
    n_days: int = 150
    seed: int = 100
    shock_day: int | None = None
    shock_bps: float = 0.0
    t_df: float = 3.5
    day_count: DayCount = "ACT/365"


def generate_g2(cfg: G2Config = G2Config()) -> SyntheticWorld:
    """Generate independent heavy-tailed synthetic dataset (G2)."""
    rng = np.random.Generator(np.random.PCG64(cfg.seed + 7919))
    n = cfg.n_bonds
    n_days = cfg.n_days

    bond_id = np.arange(n, dtype=np.int64)
    issuer_id = rng.integers(0, max(8, n // 5), size=n, dtype=np.int32)
    sector = rng.integers(0, len(SECTOR_NAMES), size=n, dtype=np.int32)
    rating = rng.choice(
        len(RATING_NAMES),
        size=n,
        p=np.array([0.04, 0.10, 0.24, 0.28, 0.18, 0.11, 0.05]),
    ).astype(np.int32)
    tenor_years = np.round(rng.uniform(0.5, 28.0, size=n), 2)
    coupon_pct = np.round(
        np.clip(2.8 + 0.52 * rating + 0.04 * tenor_years + rng.normal(0.0, 0.9, size=n), 1.5, 13.0),
        3,
    )

    # Continuous Beta-distributed latent liquidity mapped to arrival intensities
    latent_liquidity = np.clip(rng.beta(0.8, 1.3, size=n), 0.03, 0.99)
    latent_tier = np.where(
        latent_liquidity >= 0.65,
        0,
        np.where(latent_liquidity >= 0.28, 1, 2),
    ).astype(np.int32)
    arrival_prob = 0.03 + 0.44 * np.power(latent_liquidity, 1.45)

    # Distinct nonlinear spread surface (polynomial + rating-coupon-sector curvature)
    sector_offsets = np.array([6.0, 18.0, 42.0, 11.0, 29.0, 15.0], dtype=np.float64)[sector]
    rating_curve = 24.0 * np.exp(0.46 * rating)
    tenor_curve = 9.5 * np.sqrt(tenor_years) - 0.18 * tenor_years
    sector_tenor_nl = 22.0 * np.cos((sector + 0.5) * 0.9) * np.tanh((tenor_years - 12.0) / 8.0)
    liq_nl = 55.0 / (0.35 + latent_liquidity) - 45.0
    issuer_effects = rng.normal(0.0, 15.0, size=n)

    base_spread = (
        sector_offsets + rating_curve + tenor_curve + sector_tenor_nl + liq_nl + issuer_effects
    )

    # Markov 2-state volatility regime + market factor with heavy-tailed innovations + step shock
    regime = 0  # 0=calm, 1=stressed
    market_factor = np.zeros(n_days, dtype=np.float64)
    regime_vol = np.ones(n_days, dtype=np.float64)
    base_mf = 0.0
    for d in range(n_days):
        if regime == 0 and rng.random() < 0.03:
            regime = 1
        elif regime == 1 and rng.random() < 0.12:
            regime = 0
        regime_vol[d] = 1.0 if regime == 0 else 2.2
        innov = rng.standard_t(df=cfg.t_df) * 2.8 * regime_vol[d]
        base_mf = 0.92 * base_mf + innov
        post_shock = cfg.shock_day is not None and d >= cfg.shock_day
        market_factor[d] = base_mf + (cfg.shock_bps if post_shock else 0.0)

    beta = 0.70 + 0.14 * rating + 0.01 * tenor_years
    noise_scale = 4.0 + 18.0 * np.power(1.0 - latent_liquidity, 1.3)
    bond_state = np.zeros(n, dtype=np.float64)

    seq_chunks: list[np.ndarray] = []
    bond_chunks: list[np.ndarray] = []
    ts_chunks: list[np.ndarray] = []
    obs_chunks: list[np.ndarray] = []
    true_chunks: list[np.ndarray] = []
    st_chunks: list[np.ndarray] = []
    lp_chunks: list[np.ndarray] = []

    cursor = 0
    for d in range(n_days):
        bond_state = 0.97 * bond_state + rng.normal(0.0, 1.3 * regime_vol[d], size=n)
        hit = np.flatnonzero(rng.random(size=n) < arrival_prob)
        if hit.size == 0:
            continue
        hit = hit[rng.permutation(hit.size)]

        true_sp = np.maximum(
            12.0,
            base_spread[hit] + beta[hit] * market_factor[d] + bond_state[hit],
        )
        # Student-t heavy-tailed observation noise scaled by regime & illiquidity
        t_noise = rng.standard_t(df=cfg.t_df, size=hit.size)
        obs_sp = np.maximum(5.0, true_sp + t_noise * noise_scale[hit] * 0.75 * regime_vol[d])

        k = hit.size
        seq_chunks.append(np.arange(cursor, cursor + k, dtype=np.int64))
        bond_chunks.append(bond_id[hit])
        ts_chunks.append(np.full(k, float(d), dtype=np.float64))
        obs_chunks.append(obs_sp)
        true_chunks.append(true_sp)
        st_chunks.append(sector_tenor_nl[hit])
        lp_chunks.append(liq_nl[hit])
        cursor += k

    universe = BondUniverse(
        bond_id=bond_id,
        issuer_id=issuer_id,
        sector=sector,
        rating=rating,
        tenor_years=tenor_years,
        coupon_pct=coupon_pct,
        day_count=cfg.day_count,
    )

    if seq_chunks:
        trades = TradeTape(
            event_seq=np.concatenate(seq_chunks),
            bond_id=np.concatenate(bond_chunks),
            timestamp=np.concatenate(ts_chunks),
            spread_bps=np.concatenate(obs_chunks),
        )
        truth = LatentTruth(
            generator_name="G2",
            latent_liquidity=latent_liquidity,
            latent_tier=latent_tier,
            true_spread_at_trade=np.concatenate(true_chunks),
            market_factor_by_day=market_factor,
            true_sector_tenor_at_trade=np.concatenate(st_chunks),
            true_liq_premium_at_trade=np.concatenate(lp_chunks),
        )
    else:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        trades = TradeTape(empty_i, empty_i, empty_f, empty_f)
        truth = LatentTruth(
            generator_name="G2",
            latent_liquidity=latent_liquidity,
            latent_tier=latent_tier,
            true_spread_at_trade=empty_f,
            market_factor_by_day=market_factor,
            true_sector_tenor_at_trade=empty_f,
            true_liq_premium_at_trade=empty_f,
        )

    return SyntheticWorld(
        universe=universe,
        trades=trades,
        truth=truth,
        n_days=n_days,
        seed=cfg.seed,
    )
