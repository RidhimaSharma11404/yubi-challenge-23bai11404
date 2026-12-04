"""Unit tests for deterministic pricing, unit conversions, and day-count conventions."""

from __future__ import annotations

import math
from datetime import date

import pytest

from src.config import PricingConfig
from src.pricing import (
    bps_to_decimal,
    decimal_to_bps,
    price_from_spread,
    price_interval_from_spreads,
    year_fraction,
)


def test_bps_decimal_round_trip() -> None:
    for bps in (0.0, 12.5, 150.0, -25.0, 1234.567):
        assert math.isclose(decimal_to_bps(bps_to_decimal(bps)), bps, rel_tol=1e-12, abs_tol=1e-12)


def test_day_count_conventions() -> None:
    d0 = date(2026, 1, 1)
    d1 = date(2026, 7, 2)  # 182 days
    assert math.isclose(year_fraction(d0, d1, "ACT/365"), 182.0 / 365.0, rel_tol=1e-12)
    assert math.isclose(year_fraction(d0, d1, "ACT/360"), 182.0 / 360.0, rel_tol=1e-12)
    yf_30_360 = year_fraction(d0, date(2026, 7, 1), "30/360")
    assert math.isclose(yf_30_360, 180.0 / 360.0, rel_tol=1e-12)


def test_price_bounds_invert_spread_order() -> None:
    cfg = PricingConfig()
    p_lo, p_pt, p_hi = price_interval_from_spreads(
        spread_lo_bps=80.0,
        spread_point_bps=110.0,
        spread_hi_bps=150.0,
        tenor_years=5.0,
        coupon_pct=5.5,
        cfg=cfg,
    )
    assert math.isclose(p_lo, price_from_spread(150.0, 5.0, 5.5, cfg), rel_tol=1e-12)
    assert math.isclose(p_pt, price_from_spread(110.0, 5.0, 5.5, cfg), rel_tol=1e-12)
    assert math.isclose(p_hi, price_from_spread(80.0, 5.0, 5.5, cfg), rel_tol=1e-12)
    assert p_lo < p_pt < p_hi


def test_invalid_pricing_inputs_raise() -> None:
    with pytest.raises(ValueError):
        price_from_spread(float("nan"), 5.0, 5.0)
    with pytest.raises(ValueError):
        price_from_spread(100.0, 0.0, 5.0)
