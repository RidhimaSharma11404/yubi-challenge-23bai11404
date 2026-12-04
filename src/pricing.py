"""Deterministic fixed-income cash-flow discounting and spread-to-price mapping.

All unit conversions (bps vs decimal), day-count conventions, benchmark curve
interpolation, and spread-interval-to-price-interval mappings live here.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from functools import lru_cache

import numpy as np

from src.config import DayCount, PricingConfig

_DEFAULT_PRICING_CFG = PricingConfig()


def bps_to_decimal(spread_bps: float) -> float:
    """Convert basis points to decimal yield spread."""
    return spread_bps * 1e-4


def decimal_to_bps(spread_dec: float) -> float:
    """Convert decimal yield spread to basis points."""
    return spread_dec * 1e4


def year_fraction(start: date, end: date, day_count: DayCount = "ACT/365") -> float:
    """Compute accrual year fraction between two dates under the chosen convention."""
    if end <= start:
        return 0.0
    if day_count == "ACT/365":
        return (end - start).days / 365.0
    if day_count == "ACT/360":
        return (end - start).days / 360.0
    if day_count == "30/360":
        d1 = min(start.day, 30)
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        days_360 = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return max(0, days_360) / 360.0
    raise ValueError(f"Unsupported day-count convention: {day_count}")


def benchmark_rate(tenor_years: float, cfg: PricingConfig = _DEFAULT_PRICING_CFG) -> float:
    """Interpolate continuous benchmark zero rate (decimal) for a given time-to-cashflow."""
    t = max(0.0, float(tenor_years))
    return float(np.interp(t, cfg.curve_tenors, cfg.curve_rates))


def benchmark_rates_vec(
    tenors: np.ndarray, cfg: PricingConfig = _DEFAULT_PRICING_CFG
) -> np.ndarray:
    """Vectorized benchmark zero-rate interpolation."""
    return np.interp(np.maximum(0.0, tenors), cfg.curve_tenors, cfg.curve_rates)


def cashflow_schedule(
    tenor_years: float,
    coupon_pct: float,
    face_value: float = 100.0,
    freq: int = 2,
    day_count: DayCount = "ACT/365",
    settlement: date = date(2026, 1, 1),
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (times_in_years, cashflows) for a plain-vanilla fixed-coupon bond.

    Uses exact day-count accrual fractions from settlement date to scheduled payment dates.
    """
    if tenor_years <= 0.0:
        raise ValueError(f"tenor_years must be positive, got {tenor_years}")
    if coupon_pct < 0.0:
        raise ValueError(f"coupon_pct must be non-negative, got {coupon_pct}")
    if freq <= 0:
        raise ValueError(f"coupon frequency must be positive, got {freq}")

    total_days = max(1, round(tenor_years * 365.0))
    step_days = 365.0 / freq
    n_periods = max(1, math.ceil(tenor_years * freq))

    coupon_per_period = face_value * (coupon_pct / 100.0) / freq
    times = np.empty(n_periods, dtype=np.float64)
    cashflows = np.empty(n_periods, dtype=np.float64)

    for idx in range(1, n_periods + 1):
        if idx == n_periods:
            cf_day = total_days
        else:
            cf_day = max(1, round(idx * step_days))
        cf_date = settlement + timedelta(days=cf_day)
        t_i = year_fraction(settlement, cf_date, day_count)
        # Ensure strictly positive monotonic time even for very short stub tenors
        times[idx - 1] = max(t_i, 1e-4 * idx)
        cashflows[idx - 1] = coupon_per_period + (face_value if idx == n_periods else 0.0)

    return times, cashflows


@lru_cache(maxsize=16384)
def _cached_bond_schedule_and_bm(
    tenor_years: float,
    coupon_pct: float,
    face_value: float,
    freq: int,
    day_count: DayCount,
    curve_tenors: tuple[float, ...],
    curve_rates: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times, cashflows = cashflow_schedule(
        tenor_years=tenor_years,
        coupon_pct=coupon_pct,
        face_value=face_value,
        freq=freq,
        day_count=day_count,
    )
    bm_rates = np.interp(np.maximum(0.0, times), curve_tenors, curve_rates)
    times.setflags(write=False)
    cashflows.setflags(write=False)
    bm_rates.setflags(write=False)
    return times, cashflows, bm_rates


def price_from_spread(
    spread_bps: float,
    tenor_years: float,
    coupon_pct: float,
    cfg: PricingConfig = _DEFAULT_PRICING_CFG,
    day_count: DayCount | None = None,
) -> float:
    """Compute clean/dirty deterministic PV per 100 face from credit spread in bps.

    Uses continuous discounting: DF(t_i) = exp(-(r_bm(t_i) + spread_dec) * t_i),
    guaranteeing price > 0 and strict monotonicity dP/ds < 0 for all finite spreads.
    """
    if math.isnan(spread_bps):
        raise ValueError("spread_bps cannot be NaN")
    if math.isinf(spread_bps):
        return 0.0 if spread_bps > 0 else math.inf

    dc = day_count or cfg.default_day_count
    times, cashflows, bm_rates = _cached_bond_schedule_and_bm(
        float(tenor_years),
        float(coupon_pct),
        cfg.face_value,
        cfg.coupon_freq,
        dc,
        cfg.curve_tenors,
        cfg.curve_rates,
    )
    spread_dec = bps_to_decimal(spread_bps)
    exponents = -(bm_rates + spread_dec) * times
    # Guard against overflow only at extreme unphysical negative spreads
    exponents = np.minimum(exponents, 700.0)
    dfs = np.exp(exponents)
    return float(np.dot(cashflows, dfs))


def price_interval_from_spreads(
    spread_lo_bps: float,
    spread_point_bps: float,
    spread_hi_bps: float,
    tenor_years: float,
    coupon_pct: float,
    cfg: PricingConfig = _DEFAULT_PRICING_CFG,
    day_count: DayCount | None = None,
) -> tuple[float, float, float]:
    """Map [spread_lo, spread_point, spread_hi] -> (price_lo, price_point, price_hi).

    Because price is strictly decreasing in spread, lower price uses upper spread
    and upper price uses lower spread.
    """
    if math.isnan(spread_lo_bps) or math.isnan(spread_point_bps) or math.isnan(spread_hi_bps):
        raise ValueError("Spread bounds cannot be NaN")
    price_point = price_from_spread(spread_point_bps, tenor_years, coupon_pct, cfg, day_count)
    price_lo = (
        0.0
        if (math.isinf(spread_hi_bps) and spread_hi_bps > 0)
        else price_from_spread(spread_hi_bps, tenor_years, coupon_pct, cfg, day_count)
    )
    price_hi = (
        math.inf
        if (math.isinf(spread_lo_bps) and spread_lo_bps < 0)
        else price_from_spread(spread_lo_bps, tenor_years, coupon_pct, cfg, day_count)
    )
    return price_lo, price_point, price_hi


def price_diff_bps_of_par(
    spread_a_bps: float,
    spread_b_bps: float,
    tenor_years: float,
    coupon_pct: float,
    cfg: PricingConfig = _DEFAULT_PRICING_CFG,
) -> float:
    """Compute |P(spread_a) - P(spread_b)| expressed in bps of face value."""
    pa = price_from_spread(spread_a_bps, tenor_years, coupon_pct, cfg)
    pb = price_from_spread(spread_b_bps, tenor_years, coupon_pct, cfg)
    return abs(pa - pb) * (10000.0 / cfg.face_value)


def prices_from_spreads_same_bond(
    spreads_bps: np.ndarray,
    tenor_years: float,
    coupon_pct: float,
    cfg: PricingConfig = _DEFAULT_PRICING_CFG,
    day_count: DayCount | None = None,
) -> np.ndarray:
    """Vectorized PV computation for multiple spreads on the same bond."""
    dc = day_count or cfg.default_day_count
    times, cashflows, bm_rates = _cached_bond_schedule_and_bm(
        float(tenor_years),
        float(coupon_pct),
        cfg.face_value,
        cfg.coupon_freq,
        dc,
        cfg.curve_tenors,
        cfg.curve_rates,
    )
    spreads_dec = spreads_bps * 1e-4
    exponents = np.minimum(-(bm_rates[None, :] + spreads_dec[:, None]) * times[None, :], 700.0)
    return np.exp(exponents) @ cashflows
