"""FairMark-HB Valuation Engine: pure `quote(state, bond, t)` and explicit `observe(trade)`.

Strict separation of concerns:
- `quote` and `quote_batch` are 100% pure (zero state mutation).
- `observe` is the sole mutator of `EngineState` (trade tape, L2 stats, ACI, ML buffer).
- Observable-only liquidity buckets (no access to generator latent fields).
- Every quote carries full audit provenance (comps, weights, own-trade anchor,
  fired layers, ML clip/reject status, abstain flag, confidence tag).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.comps import find_comps_batch, find_comps_single
from src.config import BUCKET_NAMES, BucketName, DayCount, EngineConfig
from src.conformal import MondrianACI
from src.data.world import BondSpec, BondUniverse, LookaheadError, TradeEvent
from src.hierarchy import HierarchyStats, fuse_posterior
from src.pricing import price_interval_from_spreads
from src.residual import ResidualModel, build_feature_row

_DEFAULT_ENGINE_CFG = EngineConfig()


@dataclass(frozen=True)
class Quote:
    """Complete auditable valuation quote for a single bond at time `t`."""

    bond_id: int
    t: float
    bucket: BucketName
    spread_lo: float
    spread_point: float
    spread_hi: float
    price_lo: float
    price_point: float
    price_hi: float
    bounds_by_level: dict[float, tuple[float, float]]
    mu_comps: float
    mu_p: float
    sd_p: float
    mu_a: float
    delta: float
    n_eff: float
    comps_dispersion: float
    comp_bond_ids: np.ndarray
    comp_weights: np.ndarray
    own_trade_spread: float | None
    own_trade_age_days: float | None
    layers_fired: tuple[str, ...]
    ml_clipped: bool
    ml_rejected: bool
    ml_reject_reason: str
    abstain: bool
    confidence_tag: str
    is_infinite_interval: bool
    pricing_failed: bool = False


@dataclass(frozen=True)
class BatchQuotes:
    """Vectorized quote output for high-throughput batch valuation."""

    bond_ids: np.ndarray
    buckets: list[BucketName]
    spread_lo: np.ndarray
    spread_point: np.ndarray
    spread_hi: np.ndarray
    mu_comps: np.ndarray
    mu_p: np.ndarray
    sd_p: np.ndarray
    mu_a: np.ndarray
    delta: np.ndarray
    n_eff: np.ndarray
    abstain: np.ndarray
    ml_clipped: np.ndarray
    ml_rejected: np.ndarray
    features: np.ndarray
    day_counts: tuple[DayCount, ...] | None = None


@dataclass(frozen=True)
class MLTrainingRow:
    """Point-in-time feature snapshot paired with its realized trade label."""

    features: np.ndarray
    residual_target: float
    label_t: float


class EngineState:
    """Mutable state updated solely through `observe` and scheduled `refit_ml`."""

    def __init__(self, universe: BondUniverse, cfg: EngineConfig = _DEFAULT_ENGINE_CFG) -> None:
        self.universe = universe
        self.cfg = cfg
        n = universe.n_bonds
        self.bond_id_to_idx: dict[int, int] = {
            int(bid): idx for idx, bid in enumerate(universe.bond_id)
        }
        self.last_trade_ts: np.ndarray = np.full(n, np.nan, dtype=np.float64)
        self.last_trade_spread: np.ndarray = np.full(n, np.nan, dtype=np.float64)
        self.trade_ts_history: list[deque[float]] = [deque() for _ in range(n)]
        self.max_observed_ts: float = -float("inf")

        self.hierarchy_stats = HierarchyStats()
        self.conformal = MondrianACI(cfg.conformal)
        self.residual_model = ResidualModel(cfg.residual)
        self.ml_rows: list[MLTrainingRow] = []

        # Observable lagged market spread tracker (strictly prior days)
        self._daily_sum: dict[int, float] = {}
        self._daily_cnt: dict[int, int] = {}

        # Calibration-window sd_p history for audit confidence tags
        self.cal_sd_history: list[float] = []
        self.tag_high_sd_bps: float = cfg.tags.default_high_sd_bps
        self.tag_low_sd_bps: float = cfg.tags.default_low_sd_bps
        self.quarantined_prints: int = 0

    def observable_bucket(self, bond_idx: int, t: float) -> BucketName:
        """Compute liquidity bucket strictly from observable trade history `< t`."""
        hist = self.trade_ts_history[bond_idx]
        lb = float(self.cfg.buckets.lookback_days)
        count = 0
        last_ts = float("nan")
        for ts in reversed(hist):
            if ts >= t:
                continue
            if math.isnan(last_ts):
                last_ts = ts
            age = t - ts
            if age <= lb:
                count += 1
            else:
                break

        if math.isnan(last_ts):
            return "illiquid"
        days_since = t - last_ts
        if (
            count >= self.cfg.buckets.liquid_min_trades
            and days_since <= self.cfg.buckets.liquid_max_age_days
        ):
            return "liquid"
        if count >= self.cfg.buckets.semi_liquid_min_trades:
            return "semi_liquid"
        return "illiquid"

    def lagged_market_factor(self, t: float) -> float:
        """Return observable lagged market spread anomaly from days strictly `< floor(t)`."""
        cutoff_day = math.floor(t)
        past_days = [d for d in self._daily_sum if d < cutoff_day and self._daily_cnt[d] > 0]
        if not past_days:
            return 0.0
        # Recent 3-day weighted average minus baseline hyper mean
        past_days.sort()
        recent = past_days[-3:]
        tot_s = sum(self._daily_sum[d] for d in recent)
        tot_c = sum(self._daily_cnt[d] for d in recent)
        if tot_c == 0:
            return 0.0
        return (tot_s / tot_c) - self.cfg.hierarchy.hyper_mean_bps

    def calibrate_tag_thresholds(self) -> None:
        """Freeze confidence-tag SD thresholds strictly from calibration-window observations."""
        if len(self.cal_sd_history) < 20:
            return
        arr = np.asarray(self.cal_sd_history, dtype=np.float64)
        self.tag_high_sd_bps = float(np.percentile(arr, self.cfg.tags.high_conf_sd_pct))
        self.tag_low_sd_bps = float(np.percentile(arr, self.cfg.tags.low_conf_sd_pct))


def _assign_confidence_tag(
    abstain: bool,
    is_infinite: bool,
    sd_p: float,
    state: EngineState,
    low_evidence: bool = False,
) -> str:
    if abstain:
        return "ABSTAIN"
    if is_infinite:
        return "UNCALIBRATED"
    if low_evidence:
        return "LOW"
    if sd_p <= state.tag_high_sd_bps:
        return "HIGH"
    if sd_p <= state.tag_low_sd_bps:
        return "MEDIUM"
    return "LOW"


def _build_ml_features_for_quote(
    state: EngineState,
    bond: BondSpec,
    bucket: BucketName,
    n_eff: float,
    comps_dispersion: float,
    own_age: float | None,
    lagged_mf: float,
    mu_p: float,
    sd_p: float,
) -> np.ndarray:
    safe_own_age = (
        float(own_age)
        if own_age is not None and math.isfinite(own_age)
        else float(state.cfg.hierarchy.max_own_age_days)
    )
    return build_feature_row(
        n_eff=n_eff,
        comps_dispersion=comps_dispersion,
        own_age_days=safe_own_age,
        rating=bond.rating,
        tenor_years=bond.tenor_years,
        sector=bond.sector,
        liquidity_bucket=bucket,
        lagged_market_factor=lagged_mf,
        mu_p=mu_p,
        sd_p=sd_p,
    )


def quote(state: EngineState, bond: BondSpec, t: float) -> Quote:
    """Pure valuation function: produces an auditable `Quote` with zero state mutation."""
    if bond.bond_id not in state.bond_id_to_idx:
        raise KeyError(f"Unknown bond_id {bond.bond_id} not in universe")

    idx = state.bond_id_to_idx[bond.bond_id]
    if np.isfinite(state.last_trade_ts[idx]) and state.last_trade_ts[idx] >= t:
        raise LookaheadError(
            f"Bond {bond.bond_id} has observed trade at {state.last_trade_ts[idx]} >= query t={t}"
        )

    cfg = state.cfg
    bucket = state.observable_bucket(idx, t)

    # L1: Comparable bonds (strictly < t, self-excluded)
    comps_res = find_comps_single(
        bond=bond,
        t=t,
        universe=state.universe,
        last_trade_ts=state.last_trade_ts,
        last_trade_spread=state.last_trade_spread,
        cfg=cfg.comps,
    )

    # L2: Hierarchical Bayesian fusion
    prior_mean, prior_var = state.hierarchy_stats.cell_prior(
        bond.sector, bond.rating, cfg.hierarchy
    )
    own_ts = float(state.last_trade_ts[idx])
    own_sp_val = float(state.last_trade_spread[idx])
    if math.isfinite(own_ts) and math.isfinite(own_sp_val) and own_ts < t:
        own_age: float | None = t - own_ts
        own_spread: float | None = own_sp_val
    else:
        own_age = None
        own_spread = None

    hier_res = fuse_posterior(
        prior_mean=prior_mean,
        prior_var=prior_var,
        mu_comps=comps_res.mu_comps,
        var_comps=comps_res.var_comps,
        n_eff=comps_res.n_eff,
        own_spread=own_spread,
        own_age_days=own_age,
        cfg=cfg.hierarchy,
    )

    # L2.5: Walk-forward LightGBM residual correction
    lagged_mf = state.lagged_market_factor(t)
    features = _build_ml_features_for_quote(
        state=state,
        bond=bond,
        bucket=bucket,
        n_eff=comps_res.n_eff,
        comps_dispersion=comps_res.dispersion,
        own_age=own_age,
        lagged_mf=lagged_mf,
        mu_p=hier_res.mu_p,
        sd_p=hier_res.sd_p,
    )
    res_pred = state.residual_model.predict_single(
        features=features,
        mu_p=hier_res.mu_p,
        sd_p=hier_res.sd_p,
        n_eff=comps_res.n_eff,
    )

    # L3: Mondrian ACI spread intervals across all configured nominal levels
    bounds_by_level: dict[float, tuple[float, float]] = {}
    for lvl in cfg.conformal.levels:
        lo_l, hi_l, _ = state.conformal.predict_spread_bounds(
            bucket=bucket, mu_a=res_pred.mu_a, sd_p=hier_res.sd_p, level=lvl
        )
        bounds_by_level[lvl] = (lo_l, hi_l)

    spread_lo, spread_hi = bounds_by_level[cfg.conformal.headline_level]
    is_inf = math.isinf(spread_lo) or math.isinf(spread_hi)
    abstain = (not hier_res.used_comps) and (not hier_res.used_own_trade)

    # Deterministic cash-flow PV mapping with NaN-free abstain fallback
    pricing_failed = False
    try:
        price_lo, price_point, price_hi = price_interval_from_spreads(
            spread_lo_bps=spread_lo,
            spread_point_bps=res_pred.mu_a,
            spread_hi_bps=spread_hi,
            tenor_years=bond.tenor_years,
            coupon_pct=bond.coupon_pct,
            cfg=cfg.pricing,
            day_count=bond.day_count,
        )
        if (
            math.isnan(price_lo)
            or math.isnan(price_point)
            or math.isnan(price_hi)
            or not math.isfinite(price_point)
        ):
            raise ValueError("Non-finite price returned from pricing engine")
    except (ValueError, ZeroDivisionError, OverflowError, FloatingPointError):
        pricing_failed = True
        abstain = True
        fallback_pv = float(cfg.pricing.face_value)
        price_lo = fallback_pv
        price_point = fallback_pv
        price_hi = fallback_pv

    layers: list[str] = []
    if hier_res.used_comps:
        layers.append("L1_comps")
    layers.append("L2_hierarchy")
    if not res_pred.rejected:
        layers.append("L2.5_residual")
    layers.append("L3_ACI")

    is_low_ev = (
        bool(state.universe.low_evidence[idx])
        if state.universe.low_evidence is not None
        else False
    )
    tag = _assign_confidence_tag(abstain, is_inf, hier_res.sd_p, state, low_evidence=is_low_ev)

    return Quote(
        bond_id=bond.bond_id,
        t=float(t),
        bucket=bucket,
        spread_lo=spread_lo,
        spread_point=res_pred.mu_a,
        spread_hi=spread_hi,
        price_lo=price_lo,
        price_point=price_point,
        price_hi=price_hi,
        bounds_by_level=bounds_by_level,
        mu_comps=comps_res.mu_comps,
        mu_p=hier_res.mu_p,
        sd_p=hier_res.sd_p,
        mu_a=res_pred.mu_a,
        delta=res_pred.delta,
        n_eff=comps_res.n_eff,
        comps_dispersion=comps_res.dispersion,
        comp_bond_ids=comps_res.comp_bond_ids,
        comp_weights=comps_res.comp_weights,
        own_trade_spread=own_spread,
        own_trade_age_days=own_age,
        layers_fired=tuple(layers),
        ml_clipped=res_pred.clipped,
        ml_rejected=res_pred.rejected,
        ml_reject_reason=res_pred.reject_reason,
        abstain=abstain,
        confidence_tag=tag,
        is_infinite_interval=is_inf,
        pricing_failed=pricing_failed,
    )


def quote_batch(
    state: EngineState, bond_indices: np.ndarray, t: float
) -> BatchQuotes:
    """High-throughput vectorized batch valuation numerically matching `quote`."""
    u = state.universe
    cfg = state.cfg
    b_total = int(bond_indices.shape[0])
    q_bids = u.bond_id[bond_indices]
    q_tenors = u.tenor_years[bond_indices]
    q_ratings = u.rating[bond_indices]
    q_sectors = u.sector[bond_indices]
    q_coupons = u.coupon_pct[bond_indices]

    comps_b = find_comps_batch(
        query_bond_ids=q_bids,
        query_tenors=q_tenors,
        query_ratings=q_ratings,
        query_sectors=q_sectors,
        query_coupons=q_coupons,
        t=t,
        universe=u,
        last_trade_ts=state.last_trade_ts,
        last_trade_spread=state.last_trade_spread,
        cfg=cfg.comps,
    )

    hcfg = cfg.hierarchy
    lagged_mf = state.lagged_market_factor(t)

    # Precompute unique (sector, rating) cell priors once (at most S * R cells)
    cell_cache: dict[tuple[int, int], tuple[float, float]] = {}
    p_mean_arr = np.empty(b_total, dtype=np.float64)
    p_var_arr = np.empty(b_total, dtype=np.float64)
    for row in range(b_total):
        key = (int(q_sectors[row]), int(q_ratings[row]))
        cached = cell_cache.get(key)
        if cached is None:
            cached = state.hierarchy_stats.cell_prior(key[0], key[1], hcfg)
            cell_cache[key] = cached
        p_mean_arr[row] = cached[0]
        p_var_arr[row] = cached[1]

    p_var_safe = np.maximum(p_var_arr, hcfg.var_floor)
    tau_0 = 1.0 / p_var_safe

    used_comps = (
        (comps_b.n_eff > 0.0)
        & np.isfinite(comps_b.mu_comps)
        & np.isfinite(comps_b.var_comps)
        & (comps_b.var_comps > 0.0)
    )
    tau_comps = np.where(
        used_comps, comps_b.n_eff / np.maximum(comps_b.var_comps, hcfg.var_floor), 0.0
    )
    mu_c = np.where(used_comps, comps_b.mu_comps, 0.0)

    own_ts = state.last_trade_ts[bond_indices]
    own_sp = state.last_trade_spread[bond_indices]
    own_age_raw = t - own_ts
    used_own = (
        np.isfinite(own_ts)
        & np.isfinite(own_sp)
        & (own_age_raw > 0.0)
        & (own_age_raw <= hcfg.max_own_age_days)
    )
    var_own = np.maximum(
        hcfg.own_trade_sigma0_bps * hcfg.own_trade_sigma0_bps
        + hcfg.own_trade_gamma_bps2_per_day * np.where(used_own, own_age_raw, 0.0),
        hcfg.var_floor,
    )
    tau_own = np.where(used_own, 1.0 / var_own, 0.0)
    mu_o = np.where(used_own, own_sp, 0.0)

    tau_post = np.maximum(tau_0 + tau_comps + tau_own, 1e-12)
    var_post = np.minimum(1.0 / tau_post, p_var_safe)
    mu_p_arr = (tau_0 * p_mean_arr + tau_comps * mu_c + tau_own * mu_o) / tau_post
    sd_p_arr = np.sqrt(var_post)
    abstain_arr = (~used_comps) & (~used_own)

    # Observable bucket cache by unique bond index (fast when batch repeats universe indices)
    bucket_cache: dict[int, BucketName] = {}
    buckets: list[BucketName] = []
    bucket_codes = np.empty(b_total, dtype=np.float64)
    code_map: dict[BucketName, float] = {"liquid": 0.0, "semi_liquid": 1.0, "illiquid": 2.0}
    for row in range(b_total):
        idx_i = int(bond_indices[row])
        b_name = bucket_cache.get(idx_i)
        if b_name is None:
            b_name = state.observable_bucket(idx_i, t)
            bucket_cache[idx_i] = b_name
        buckets.append(b_name)
        bucket_codes[row] = code_map[b_name]

    X_feat = np.column_stack(
        [
            comps_b.n_eff,
            comps_b.dispersion,
            np.where(used_own, own_age_raw, hcfg.max_own_age_days),
            q_ratings.astype(np.float64),
            q_tenors,
            q_sectors.astype(np.float64),
            bucket_codes,
            np.full(b_total, lagged_mf, dtype=np.float64),
            mu_p_arr,
            sd_p_arr,
        ]
    )

    mu_a_arr, delta_arr, clipped_arr, rejected_arr = state.residual_model.predict_batch(
        X=X_feat, mu_p=mu_p_arr, sd_p=sd_p_arr, n_eff=comps_b.n_eff
    )

    q_mults = {
        b: state.conformal.get_radius_multiplier(b, cfg.conformal.headline_level)
        for b in BUCKET_NAMES
    }
    spread_lo = np.empty(b_total, dtype=np.float64)
    spread_hi = np.empty(b_total, dtype=np.float64)
    scale_floor = cfg.conformal.score_scale_floor

    for row, b_name in enumerate(buckets):
        qm = q_mults[b_name]
        if math.isinf(qm):
            spread_lo[row] = -float("inf")
            spread_hi[row] = float("inf")
        else:
            hw = qm * max(float(sd_p_arr[row]), scale_floor)
            spread_lo[row] = mu_a_arr[row] - hw
            spread_hi[row] = mu_a_arr[row] + hw

    batch_day_counts: tuple[DayCount, ...] | None = (
        tuple(u.day_counts[int(i)] for i in bond_indices)
        if u.day_counts is not None
        else None
    )

    return BatchQuotes(
        bond_ids=q_bids,
        buckets=buckets,
        spread_lo=spread_lo,
        spread_point=mu_a_arr,
        spread_hi=spread_hi,
        mu_comps=comps_b.mu_comps,
        mu_p=mu_p_arr,
        sd_p=sd_p_arr,
        mu_a=mu_a_arr,
        delta=delta_arr,
        n_eff=comps_b.n_eff,
        abstain=abstain_arr,
        ml_clipped=clipped_arr,
        ml_rejected=rejected_arr,
        features=X_feat,
        day_counts=batch_day_counts,
    )


def build_snapshot_for_quote(state: EngineState, q: Quote) -> np.ndarray:
    """Reconstruct the exact point-in-time ML feature vector from an issued `Quote`."""
    idx = state.bond_id_to_idx[q.bond_id]
    return build_feature_row(
        n_eff=q.n_eff,
        comps_dispersion=q.comps_dispersion,
        own_age_days=(
            float(q.own_trade_age_days)
            if q.own_trade_age_days is not None
            else float(state.cfg.hierarchy.max_own_age_days)
        ),
        rating=int(state.universe.rating[idx]),
        tenor_years=float(state.universe.tenor_years[idx]),
        sector=int(state.universe.sector[idx]),
        liquidity_bucket=q.bucket,
        lagged_market_factor=state.lagged_market_factor(q.t),
        mu_p=q.mu_p,
        sd_p=q.sd_p,
    )


def _is_outlier_print(
    state: EngineState, issued_quote: Quote | None, spread_bps: float
) -> bool:
    pg = state.cfg.print_guard
    if not pg.enabled or issued_quote is None or not math.isfinite(issued_quote.mu_a):
        return False
    b_state = state.conformal.buckets[issued_quote.bucket]
    if len(b_state.scores) < pg.min_conformal_scores:
        return False
    sd_safe = max(issued_quote.sd_p, 1.0) if math.isfinite(issued_quote.sd_p) else 1.0
    limit = max(pg.min_abs_deviation_bps, pg.sd_multiplier * sd_safe)
    return abs(spread_bps - issued_quote.mu_a) > limit


def observe(
    state: EngineState,
    trade: TradeEvent,
    issued_quote: Quote | None = None,
    snapshot_features: np.ndarray | None = None,
    record_calibration_sd: bool = False,
) -> None:
    """Explicit state update after observing a realized market trade."""
    idx = state.bond_id_to_idx[trade.bond_id]
    ts = float(trade.timestamp)
    sp = float(trade.spread_bps)
    if not (math.isfinite(ts) and math.isfinite(sp)):
        return
    if ts < state.max_observed_ts:
        raise LookaheadError(
            f"Out-of-order trade timestamp {ts} < max_observed_ts {state.max_observed_ts}"
        )

    if _is_outlier_print(state, issued_quote, sp):
        state.quarantined_prints += 1
        state.max_observed_ts = max(state.max_observed_ts, ts)
        return

    # 1. Update conformal ACI using the interval that was ACTUALLY issued
    if issued_quote is not None:
        state.conformal.observe(
            bucket=issued_quote.bucket,
            y_spread=sp,
            mu_a=issued_quote.mu_a,
            sd_p=issued_quote.sd_p,
            issued_bounds_by_level=issued_quote.bounds_by_level,
        )
        if snapshot_features is not None and math.isfinite(sp) and math.isfinite(issued_quote.mu_p):
            state.ml_rows.append(
                MLTrainingRow(
                    features=snapshot_features,
                    residual_target=sp - issued_quote.mu_p,
                    label_t=ts,
                )
            )
        if record_calibration_sd and math.isfinite(issued_quote.sd_p):
            state.cal_sd_history.append(issued_quote.sd_p)

    # 2. Update L2 hierarchical sufficient stats and own-trade / comps tracker
    sector = int(state.universe.sector[idx])
    rating = int(state.universe.rating[idx])
    state.hierarchy_stats.update(sector, rating, sp)

    state.last_trade_ts[idx] = ts
    state.last_trade_spread[idx] = sp
    state.trade_ts_history[idx].append(ts)
    # Trim trade timestamps older than max lookback to bound memory
    max_lb = float(state.cfg.buckets.lookback_days) + 1.0
    hist = state.trade_ts_history[idx]
    while len(hist) > 1 and (ts - hist[0]) > max_lb:
        hist.popleft()

    day_key = int(math.floor(ts))
    state._daily_sum[day_key] = state._daily_sum.get(day_key, 0.0) + sp
    state._daily_cnt[day_key] = state._daily_cnt.get(day_key, 0) + 1
    state.max_observed_ts = max(state.max_observed_ts, ts)


def refit_ml(state: EngineState, current_t: float) -> bool:
    """Walk-forward refit of L2.5 residual model using strictly lagged labeled rows."""
    lag = float(state.cfg.residual.label_lag_days)
    cutoff = current_t - lag
    eligible = [row for row in state.ml_rows if row.label_t <= cutoff and row.label_t < current_t]
    if len(eligible) < state.cfg.residual.min_train_rows:
        return False
    if len(eligible) > 10000:
        eligible = eligible[-10000:]
    X = np.vstack([row.features for row in eligible])
    r = np.array([row.residual_target for row in eligible], dtype=np.float64)
    return state.residual_model.fit(X, r, refit_t=current_t)
