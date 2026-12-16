"""Common broker adapter interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from ..portfolio import ClosedTrade, Position


@dataclass(frozen=True)
class Bar:
    """One CLOSED 1-minute candle (bid prices). ``spread`` is in price units."""
    time_ns: int
    open: float
    high: float
    low: float
    close: float
    spread: float
    duration_ns: int = 60_000_000_000

    @property
    def close_time_ns(self) -> int:
        return self.time_ns + self.duration_ns


@dataclass(frozen=True)
class OrderRequest:
    direction: str
    lots: float
    sl: float
    tp: float
    ref_price: float
    risk_amount: float
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class OrderResult:
    accepted: bool
    reason: str = ""
    fill_price: Optional[float] = None
    position_id: Optional[int] = None


class BrokerAdapter(ABC):
    name = "base"
    executes_real_orders = False

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def submit_order(self, req: OrderRequest, bar: Bar) -> OrderResult:
        """Market order executed at the open of ``bar``."""

    @abstractmethod
    def close_position(self, pos_id: int, bar: Bar, reason: str, at: str = "open") -> Optional[ClosedTrade]: ...

    @abstractmethod
    def process_bar(self, bar: Bar) -> list[ClosedTrade]:
        """Apply stop-loss / take-profit logic (or reconcile with the broker) for ``bar``."""

    @abstractmethod
    def open_positions(self) -> list[Position]: ...

    @abstractmethod
    def equity(self, bar: Bar) -> float: ...

    @abstractmethod
    def balance(self) -> float: ...
