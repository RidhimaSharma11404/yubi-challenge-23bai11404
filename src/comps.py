"""L1 Comparable-Bonds Engine (vectorized chunked distance, freshness, top-k).

Guarantees:
- Self-exclusion: the target bond is NEVER included in its own comparable set.
- Strict causality: only peer trades strictly before query time `t` (`ts < t`) qualify.
- Determinism: `np.argpartition` candidate ties are broken via explicit `np.lexsort`
  on `(distance, bond_id)`.
- Numerical parity between single-bond and chunked batch paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import CompsConfig
from src.data.world import BondSpec, BondUniverse

_DEFAULT_COMPS_CFG = CompsConfig()


@dataclass(frozen=True)
class CompsResult:
    """Output of L1 comparable-bond estimation for a single bond."""

    mu_comps: float  # NaN when n_eff == 0
    var_comps: float  # +inf when n_eff == 0
    n_eff: float
    dispersion: float
    comp_bond_ids: np.ndarray
    comp_weights: np.ndarray
    comp_spreads: np.ndarray


@dataclass(frozen=True)
class CompsBatchResult:
    """Vectorized batch output of L1 comparable-bond estimation for B query bonds."""

    mu_comps: np.ndarray  # (B,)
    var_comps: np.ndarray  # (B,)
    n_eff: np.ndarray  # (B,)
    dispersion: np.ndarray  # (B,)


def _compute_distance_vector(
    target_tenor: float,
    target_rating: int,
    target_sector: int,
    target_coupon: float,
    elig_tenor: np.ndarray,
    elig_rating: np.ndarray,
    elig_sector: np.ndarray,
    elig_coupon: np.ndarray,
    cfg: CompsConfig,
) -> np.ndarray:
    d_tenor = (target_tenor - elig_tenor) / cfg.tenor_scale
    d_rating = (float(target_rating) - elig_rating.astype(np.float64)) / cfg.rating_scale
    d_sector = np.where(elig_sector != target_sector, cfg.sector_penalty, 0.0)
    d_coupon = (target_coupon - elig_coupon) / cfg.coupon_scale
    return np.sqrt(d_tenor * d_tenor + d_rating * d_rating + d_sector * d_sector + d_coupon * d_coupon)


def find_comps_single(
    bond: BondSpec,
    t: float,
    universe: BondUniverse,
    last_trade_ts: np.ndarray,
    last_trade_spread: np.ndarray,
    cfg: CompsConfig = _DEFAULT_COMPS_CFG,
) -> CompsResult:
    """Compute top-k comparable bonds for a single target bond strictly before time `t`."""
    ages = t - last_trade_ts
    # Strict causality (ages > 0 => ts < t) and self-exclusion (bond_id != bond.bond_id)
    elig_mask = (
        (universe.bond_id != bond.bond_id)
        & np.isfinite(last_trade_spread)
        & np.isfinite(last_trade_ts)
        & (ages > 0.0)
        & (ages <= cfg.max_comp_age_days)
    )
    elig_idx = np.flatnonzero(elig_mask)
    if elig_idx.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return CompsResult(
            mu_comps=float("nan"),
            var_comps=float("inf"),
            n_eff=0.0,
            dispersion=0.0,
            comp_bond_ids=empty_i,
            comp_weights=empty_f,
            comp_spreads=empty_f,
        )

    elig_bids = universe.bond_id[elig_idx]
    dist = _compute_distance_vector(
        target_tenor=bond.tenor_years,
        target_rating=bond.rating,
        target_sector=bond.sector,
        target_coupon=bond.coupon_pct,
        elig_tenor=universe.tenor_years[elig_idx],
        elig_rating=universe.rating[elig_idx],
        elig_sector=universe.sector[elig_idx],
        elig_coupon=universe.coupon_pct[elig_idx],
        cfg=cfg,
    )

    k = min(cfg.top_k, elig_idx.size)
    if elig_idx.size > k:
        # Take exact k smallest distances, tie-breaking deterministically on bond_id.
        # To avoid argpartition boundary ties dropping a smaller bond_id, sort if tied at kth.
        cand_pos = np.argpartition(dist, k - 1)[:k]
        kth_dist = float(np.max(dist[cand_pos]))
        tied_or_less = np.flatnonzero(dist <= kth_dist + 1e-12)
        order_sub = np.lexsort((elig_bids[tied_or_less], dist[tied_or_less]))
        chosen_pos = tied_or_less[order_sub[:k]]
    else:
        order = np.lexsort((elig_bids, dist))
        chosen_pos = order

    chosen_idx = elig_idx[chosen_pos]
    dist_k = dist[chosen_pos]
    age_k = ages[chosen_idx]
    spreads_k = last_trade_spread[chosen_idx]
    bids_k = universe.bond_id[chosen_idx]

    ln2 = 0.6931471805599453
    w_dist = np.exp(-0.5 * (dist_k / cfg.distance_bandwidth) ** 2)
    w_fresh = np.exp(-ln2 * age_k / cfg.freshness_half_life_days)
    w_raw = w_dist * w_fresh
    w_sum = float(np.sum(w_raw))

    if w_sum <= cfg.n_eff_floor:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return CompsResult(
            mu_comps=float("nan"),
            var_comps=float("inf"),
            n_eff=0.0,
            dispersion=0.0,
            comp_bond_ids=empty_i,
            comp_weights=empty_f,
            comp_spreads=empty_f,
        )

    w = w_raw / w_sum
    kish_n = 1.0 / float(np.dot(w, w))
    n_eff = float(min(w_sum, kish_n))
    mu_comps = float(np.dot(w, spreads_k))
    var_w = float(np.dot(w, (spreads_k - mu_comps) ** 2))
    dispersion = float(np.sqrt(max(var_w, 0.0)))
    var_comps = max(var_w, cfg.var_floor)

    return CompsResult(
        mu_comps=mu_comps,
        var_comps=var_comps,
        n_eff=n_eff,
        dispersion=dispersion,
        comp_bond_ids=bids_k,
        comp_weights=w,
        comp_spreads=spreads_k,
    )


def find_comps_batch(
    query_bond_ids: np.ndarray,
    query_tenors: np.ndarray,
    query_ratings: np.ndarray,
    query_sectors: np.ndarray,
    query_coupons: np.ndarray,
    t: float,
    universe: BondUniverse,
    last_trade_ts: np.ndarray,
    last_trade_spread: np.ndarray,
    cfg: CompsConfig = _DEFAULT_COMPS_CFG,
) -> CompsBatchResult:
    """Chunked vectorized L1 comparable-bonds computation for B query bonds at time `t`.

    Produces results numerically identical to calling `find_comps_single` per bond.
    """
    b_total = int(query_bond_ids.shape[0])
    mu_out = np.full(b_total, np.nan, dtype=np.float64)
    var_out = np.full(b_total, np.inf, dtype=np.float64)
    neff_out = np.zeros(b_total, dtype=np.float64)
    disp_out = np.zeros(b_total, dtype=np.float64)

    if b_total == 0:
        return CompsBatchResult(mu_out, var_out, neff_out, disp_out)

    ages_all = t - last_trade_ts
    active_mask = (
        np.isfinite(last_trade_spread)
        & np.isfinite(last_trade_ts)
        & (ages_all > 0.0)
        & (ages_all <= cfg.max_comp_age_days)
    )
    active_idx = np.flatnonzero(active_mask)
    m = int(active_idx.size)
    if m == 0:
        return CompsBatchResult(mu_out, var_out, neff_out, disp_out)

    act_bids = universe.bond_id[active_idx]
    act_tenors = universe.tenor_years[active_idx]
    act_ratings = universe.rating[active_idx].astype(np.float64)
    act_sectors = universe.sector[active_idx]
    act_coupons = universe.coupon_pct[active_idx]
    act_ages = ages_all[active_idx]
    act_spreads = last_trade_spread[active_idx]

    ln2 = 0.6931471805599453
    act_w_fresh = np.exp(-ln2 * act_ages / cfg.freshness_half_life_days)
    k_target = cfg.top_k

    for start in range(0, b_total, cfg.chunk_size):
        end = min(b_total, start + cfg.chunk_size)
        qbids = query_bond_ids[start:end, None]
        qt = query_tenors[start:end, None]
        qr = query_ratings[start:end, None].astype(np.float64)
        qs = query_sectors[start:end, None]
        qc = query_coupons[start:end, None]

        d_t = (qt - act_tenors[None, :]) / cfg.tenor_scale
        d_r = (qr - act_ratings[None, :]) / cfg.rating_scale
        d_s = np.where(qs != act_sectors[None, :], cfg.sector_penalty, 0.0)
        d_c = (qc - act_coupons[None, :]) / cfg.coupon_scale
        dist_sq_mat = d_t * d_t + d_r * d_r + d_s * d_s + d_c * d_c

        # Self-exclusion: set distance of matching bond_id to +inf
        self_mask = qbids == act_bids[None, :]
        if np.any(self_mask):
            dist_sq_mat[self_mask] = np.inf

        chunk_b = end - start
        if m > k_target:
            # Partition on squared distance (monotonic), taking sqrt only on top-k candidates
            part_k1 = np.argpartition(dist_sq_mat, k_target, axis=1)[:, : k_target + 1]
            part_d1 = np.sqrt(np.take_along_axis(dist_sq_mat, part_k1, axis=1))
            top_cand_all = part_k1[:, :k_target]
            top_d_all = part_d1[:, :k_target]
            kth_dists = np.max(top_d_all, axis=1)
            next_dists = part_d1[:, k_target]
            fast_rows = np.all(np.isfinite(top_d_all), axis=1) & (
                next_dists > kth_dists + 1e-12
            )

            if np.any(fast_rows):
                f_idx = np.flatnonzero(fast_rows)
                f_cand = top_cand_all[f_idx]
                f_dist = top_d_all[f_idx]
                f_w_raw = np.exp(-0.5 * (f_dist / cfg.distance_bandwidth) ** 2) * act_w_fresh[f_cand]
                f_w_sum = np.sum(f_w_raw, axis=1)
                good = f_w_sum > cfg.n_eff_floor
                if np.any(good):
                    g_pos = f_idx[good]
                    g_cand = f_cand[good]
                    g_w_raw = f_w_raw[good]
                    g_w_sum = f_w_sum[good]
                    g_w = g_w_raw / g_w_sum[:, None]
                    kish = 1.0 / np.sum(g_w * g_w, axis=1)
                    g_neff = np.minimum(g_w_sum, kish)
                    g_sp = act_spreads[g_cand]
                    g_mu = np.sum(g_w * g_sp, axis=1)
                    g_var_w = np.sum(g_w * (g_sp - g_mu[:, None]) ** 2, axis=1)

                    out_idx = start + g_pos
                    mu_out[out_idx] = g_mu
                    var_out[out_idx] = np.maximum(g_var_w, cfg.var_floor)
                    neff_out[out_idx] = g_neff
                    disp_out[out_idx] = np.sqrt(np.maximum(g_var_w, 0.0))

            slow_rows = np.flatnonzero(~fast_rows)
        else:
            part_k1 = None
            part_d1 = None
            slow_rows = np.arange(chunk_b)

        for row in slow_rows:
            dist_row = np.sqrt(dist_sq_mat[row])
            if part_k1 is not None and part_d1 is not None:
                top_d = part_d1[row, :k_target]
                if np.all(np.isfinite(top_d)):
                    kth_dist = float(np.max(top_d))
                    tied_or_less = np.flatnonzero(dist_row <= kth_dist + 1e-12)
                    order_sub = np.lexsort((act_bids[tied_or_less], dist_row[tied_or_less]))
                    chosen_pos = tied_or_less[order_sub[:k_target]]
                else:
                    valid_pos = np.flatnonzero(np.isfinite(dist_row))
                    if valid_pos.size == 0:
                        continue
                    k = min(k_target, int(valid_pos.size))
                    order_sub = np.lexsort((act_bids[valid_pos], dist_row[valid_pos]))
                    chosen_pos = valid_pos[order_sub[:k]]
            else:
                valid_pos = np.flatnonzero(np.isfinite(dist_row))
                if valid_pos.size == 0:
                    continue
                k = min(k_target, int(valid_pos.size))
                order = np.lexsort((act_bids[valid_pos], dist_row[valid_pos]))
                chosen_pos = valid_pos[order[:k]]

            dist_k = dist_row[chosen_pos]
            w_raw = np.exp(-0.5 * (dist_k / cfg.distance_bandwidth) ** 2) * act_w_fresh[chosen_pos]
            w_sum = float(np.sum(w_raw))
            if w_sum <= cfg.n_eff_floor:
                continue

            w = w_raw / w_sum
            kish_n = 1.0 / float(np.dot(w, w))
            n_eff = float(min(w_sum, kish_n))
            sp_k = act_spreads[chosen_pos]
            mu = float(np.dot(w, sp_k))
            var_w = float(np.dot(w, (sp_k - mu) ** 2))

            out_i = start + int(row)
            mu_out[out_i] = mu
            var_out[out_i] = max(var_w, cfg.var_floor)
            neff_out[out_i] = n_eff
            disp_out[out_i] = float(np.sqrt(max(var_w, 0.0)))

    return CompsBatchResult(mu_out, var_out, neff_out, disp_out)
