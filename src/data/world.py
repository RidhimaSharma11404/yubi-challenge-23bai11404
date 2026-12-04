"""Observable-only market world structures and lookahead-guarded data store.

Latent truth lives exclusively in `LatentTruth`, which the valuation engine
never receives or imports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import DayCount


class LookaheadError(RuntimeError):
    """Raised when a component attempts to read trades at or after query time t."""


@dataclass(frozen=True)
class BondSpec:
    """Observable static specification of a single bond (zero latent fields)."""

    bond_id: int
    issuer_id: int
    sector: int
    rating: int
    tenor_years: float
    coupon_pct: float
    day_count: DayCount = "ACT/365"


@dataclass(frozen=True)
class BondUniverse:
    """Struct-of-arrays observable bond universe (zero latent fields)."""

    bond_id: np.ndarray  # (N,) int64
    issuer_id: np.ndarray  # (N,) int32
    sector: np.ndarray  # (N,) int32
    rating: np.ndarray  # (N,) int32
    tenor_years: np.ndarray  # (N,) float64
    coupon_pct: np.ndarray  # (N,) float64
    day_count: DayCount = "ACT/365"
    day_counts: tuple[DayCount, ...] | None = None
    low_evidence: np.ndarray | None = None  # (N,) bool

    @property
    def n_bonds(self) -> int:
        return int(self.bond_id.shape[0])

    def bond_spec(self, idx: int) -> BondSpec:
        """Return observable `BondSpec` for universe row `idx`."""
        dc: DayCount = self.day_counts[idx] if self.day_counts is not None else self.day_count
        return BondSpec(
            bond_id=int(self.bond_id[idx]),
            issuer_id=int(self.issuer_id[idx]),
            sector=int(self.sector[idx]),
            rating=int(self.rating[idx]),
            tenor_years=float(self.tenor_years[idx]),
            coupon_pct=float(self.coupon_pct[idx]),
            day_count=dc,
        )


@dataclass(frozen=True)
class TradeEvent:
    """Single observed market trade event."""

    event_seq: int
    bond_id: int
    timestamp: float
    spread_bps: float


@dataclass(frozen=True)
class TradeTape:
    """Struct-of-arrays observed trade tape sorted by (timestamp, event_seq)."""

    event_seq: np.ndarray  # (M,) int64
    bond_id: np.ndarray  # (M,) int64
    timestamp: np.ndarray  # (M,) float64
    spread_bps: np.ndarray  # (M,) float64

    @property
    def n_trades(self) -> int:
        return int(self.event_seq.shape[0])

    def event_at(self, idx: int) -> TradeEvent:
        return TradeEvent(
            event_seq=int(self.event_seq[idx]),
            bond_id=int(self.bond_id[idx]),
            timestamp=float(self.timestamp[idx]),
            spread_bps=float(self.spread_bps[idx]),
        )


@dataclass(frozen=True)
class LatentTruth:
    """Generator ground truth for diagnostic oracle evaluation only.

    NEVER passed to the pricing/inference engine.
    """

    generator_name: str
    latent_liquidity: np.ndarray  # (N,) float64 in (0, 1]
    latent_tier: np.ndarray  # (N,) int32 (0=liquid, 1=semi, 2=illiquid)
    true_spread_at_trade: np.ndarray  # (M,) float64
    market_factor_by_day: np.ndarray  # (n_days,) float64
    true_sector_tenor_at_trade: np.ndarray  # (M,) float64
    true_liq_premium_at_trade: np.ndarray  # (M,) float64


@dataclass(frozen=True)
class SyntheticWorld:
    """Complete synthetic dataset bundling observable inputs and separate oracle truth."""

    universe: BondUniverse
    trades: TradeTape
    truth: LatentTruth
    n_days: int
    seed: int


class NoLookaheadStore:
    """Wrapper around `TradeTape` that enforces strict `timestamp < current_t` access.

    Used in invariant test I8 and auditable backtesting to guarantee that any
    read touching `timestamp >= current_t` fails loudly with `LookaheadError`.
    """

    def __init__(self, universe: BondUniverse, trades: TradeTape) -> None:
        self.universe = universe
        self._trades = trades
        self._current_t: float = -float("inf")
        # Map bond_id -> index in universe
        self.bond_id_to_idx: dict[int, int] = {
            int(bid): idx for idx, bid in enumerate(universe.bond_id)
        }

    def set_query_time(self, t: float) -> None:
        """Advance current query clock `t` (must be non-decreasing)."""
        if t < self._current_t:
            raise LookaheadError(f"Clock moved backward: {t} < {self._current_t}")
        self._current_t = float(t)

    @property
    def current_t(self) -> float:
        return self._current_t

    def read_trades_before(self, t: float) -> TradeTape:
        """Return strictly earlier trades (`timestamp < t`).

        Raises `LookaheadError` if `t > self._current_t`.
        """
        if t > self._current_t:
            raise LookaheadError(
                f"Attempted read at t={t} beyond current query clock {self._current_t}"
            )
        mask = self._trades.timestamp < t
        return TradeTape(
            event_seq=self._trades.event_seq[mask],
            bond_id=self._trades.bond_id[mask],
            timestamp=self._trades.timestamp[mask],
            spread_bps=self._trades.spread_bps[mask],
        )

    def read_trade_slice(self, idx: int) -> TradeEvent:
        """Read a single trade event strictly before `self._current_t`."""
        ts = float(self._trades.timestamp[idx])
        if ts >= self._current_t:
            raise LookaheadError(
                f"Attempted direct read of trade at timestamp={ts} >= query clock={self._current_t}"
            )
        return self._trades.event_at(idx)
