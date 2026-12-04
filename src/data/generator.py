"""Synthetic Market Generator G1 (misspecified closed-form DGP with known nonlinear terms).

Uses a single `np.random.Generator(np.random.PCG64(seed))` per run and stores
latent truth in `LatentTruth`, completely isolated from the observable universe
and trade tape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import RATING_NAMES, SECTOR_NAMES, DayCount
from src.data.world import BondUniverse, LatentTruth, SyntheticWorld, TradeTape


@dataclass(frozen=True)
class G1Config:
    """Parameters for synthetic generator G1."""

    n_bonds: int = 1000
    n_days: int = 150
    seed: int = 100
    shock_day: int | None = None
    shock_bps: float = 0.0
    shock_vol_mult: float = 1.0
    include_nonlinear_terms: bool = True
    day_count: DayCount = "ACT/365"


def generate_g1(cfg: G1Config = G1Config()) -> SyntheticWorld:
    """Generate synthetic bond universe, trade tape, and isolated latent truth (G1)."""
    rng = np.random.Generator(np.random.PCG64(cfg.seed))
    n = cfg.n_bonds
    n_days = cfg.n_days

    bond_id = np.arange(n, dtype=np.int64)
    n_issuers = max(10, n // 4)
    issuer_id = rng.integers(0, n_issuers, size=n, dtype=np.int32)
    sector = rng.integers(0, len(SECTOR_NAMES), size=n, dtype=np.int32)

    # Rating distribution skewed toward IG/crossover (AAA..CCC)
    rating_probs = np.array([0.05, 0.12, 0.25, 0.30, 0.15, 0.09, 0.04], dtype=np.float64)
    rating = rng.choice(len(RATING_NAMES), size=n, p=rating_probs).astype(np.int32)

    tenor_years = np.round(rng.uniform(1.0, 30.0, size=n), 2)
    coupon_pct = np.round(
        np.clip(3.2 + 0.45 * rating + 0.05 * tenor_years + rng.normal(0.0, 0.7, size=n), 2.0, 12.0),
        3,
    )

    # Latent liquidity tiers: 0=liquid (25%), 1=semi-liquid (35%), 2=illiquid (40%)
    latent_tier = rng.choice(3, size=n, p=[0.25, 0.35, 0.40]).astype(np.int32)
    latent_liquidity = np.empty(n, dtype=np.float64)
    arrival_prob = np.empty(n, dtype=np.float64)
    for tier, (liq_lo, liq_hi, p_arr) in enumerate(
        [(0.72, 1.00, 0.46), (0.32, 0.65, 0.19), (0.04, 0.24, 0.045)]
    ):
        mask = latent_tier == tier
        cnt = int(mask.sum())
        if cnt > 0:
            latent_liquidity[mask] = rng.uniform(liq_lo, liq_hi, size=cnt)
            arrival_prob[mask] = p_arr

    # Static structural spread components
    sector_base = np.array([0.0, 14.0, 34.0, 8.0, 22.0, 18.0], dtype=np.float64)[sector]
    rating_base = np.array([28.0, 46.0, 78.0, 125.0, 225.0, 365.0, 580.0], dtype=np.float64)[
        rating
    ]
    if cfg.include_nonlinear_terms:
        tenor_effect = 14.0 * np.log1p(tenor_years)
        coupon_effect = -1.6 * (coupon_pct - 5.5)
        sector_tenor_term = 28.0 * np.sin((sector + 1.0) * 1.1) * ((tenor_years - 10.0) / 10.0)
        liq_premium_term = 42.0 * np.exp(-3.0 * latent_liquidity) - 10.0
    else:
        tenor_effect = np.zeros(n, dtype=np.float64)
        coupon_effect = np.zeros(n, dtype=np.float64)
        sector_tenor_term = np.zeros(n, dtype=np.float64)
        liq_premium_term = np.zeros(n, dtype=np.float64)

    bond_idio = rng.normal(0.0, 12.0, size=n)

    static_spread = (
        sector_base
        + rating_base
        + tenor_effect
        + coupon_effect
        + bond_idio
        + sector_tenor_term
        + liq_premium_term
    )

    # Market factor AR(1) + optional true step shock
    market_factor = np.zeros(n_days, dtype=np.float64)
    base_mf = 0.0
    for d in range(n_days):
        post_shock = cfg.shock_day is not None and d >= cfg.shock_day
        vol = 3.5 * (cfg.shock_vol_mult if post_shock else 1.0)
        base_mf = 0.94 * base_mf + rng.normal(0.0, vol)
        market_factor[d] = base_mf + (cfg.shock_bps if post_shock else 0.0)

    # Bond sensitivity to market factor grows slightly with rating & tenor
    beta = 0.65 + 0.12 * rating + 0.015 * tenor_years
    noise_sd_by_bond = 4.5 + 21.0 * np.power(1.0 - latent_liquidity, 1.5)

    # Slow per-bond AR(1) idiosyncratic drift
    bond_drift = np.zeros(n, dtype=np.float64)

    ev_seq_list: list[np.ndarray] = []
    ev_bond_list: list[np.ndarray] = []
    ev_ts_list: list[np.ndarray] = []
    ev_spread_list: list[np.ndarray] = []
    ev_true_list: list[np.ndarray] = []
    ev_st_list: list[np.ndarray] = []
    ev_lp_list: list[np.ndarray] = []

    seq_cursor = 0
    for d in range(n_days):
        bond_drift = 0.98 * bond_drift + rng.normal(0.0, 1.2, size=n)
        traded_mask = rng.random(size=n) < arrival_prob
        traded_ids = np.flatnonzero(traded_mask)
        k = traded_ids.shape[0]
        if k == 0:
            continue

        # Order intra-day trades randomly via RNG permutation for realism
        perm = rng.permutation(k)
        traded_ids = traded_ids[perm]

        true_sp = np.maximum(
            10.0,
            static_spread[traded_ids] + beta[traded_ids] * market_factor[d] + bond_drift[traded_ids],
        )
        post_shock = cfg.shock_day is not None and d >= cfg.shock_day
        vol_mult = cfg.shock_vol_mult if post_shock else 1.0
        obs_noise = rng.normal(0.0, noise_sd_by_bond[traded_ids] * vol_mult)
        obs_sp = np.maximum(5.0, true_sp + obs_noise)

        ev_seq_list.append(np.arange(seq_cursor, seq_cursor + k, dtype=np.int64))
        ev_bond_list.append(bond_id[traded_ids])
        ev_ts_list.append(np.full(k, float(d), dtype=np.float64))
        ev_spread_list.append(obs_sp)
        ev_true_list.append(true_sp)
        ev_st_list.append(sector_tenor_term[traded_ids])
        ev_lp_list.append(liq_premium_term[traded_ids])
        seq_cursor += k

    universe = BondUniverse(
        bond_id=bond_id,
        issuer_id=issuer_id,
        sector=sector,
        rating=rating,
        tenor_years=tenor_years,
        coupon_pct=coupon_pct,
        day_count=cfg.day_count,
    )

    if ev_seq_list:
        trades = TradeTape(
            event_seq=np.concatenate(ev_seq_list),
            bond_id=np.concatenate(ev_bond_list),
            timestamp=np.concatenate(ev_ts_list),
            spread_bps=np.concatenate(ev_spread_list),
        )
        truth = LatentTruth(
            generator_name="G1",
            latent_liquidity=latent_liquidity,
            latent_tier=latent_tier,
            true_spread_at_trade=np.concatenate(ev_true_list),
            market_factor_by_day=market_factor,
            true_sector_tenor_at_trade=np.concatenate(ev_st_list),
            true_liq_premium_at_trade=np.concatenate(ev_lp_list),
        )
    else:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        trades = TradeTape(empty_i64, empty_i64, empty_f64, empty_f64)
        truth = LatentTruth(
            generator_name="G1",
            latent_liquidity=latent_liquidity,
            latent_tier=latent_tier,
            true_spread_at_trade=empty_f64,
            market_factor_by_day=market_factor,
            true_sector_tenor_at_trade=empty_f64,
            true_liq_premium_at_trade=empty_f64,
        )

    return SyntheticWorld(
        universe=universe,
        trades=trades,
        truth=truth,
        n_days=n_days,
        seed=cfg.seed,
    )
