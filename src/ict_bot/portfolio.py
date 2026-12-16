"""Position and account state."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str = "EURUSD"
    pip_size: float = 0.0001
    contract_size: float = 100000.0
    quote_to_account: float = 1.0       # quote-currency -> account-currency rate (fixed; simplification)
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 5.0
    min_stop_pips: float = 3.0
    leverage: float = 30.0

    @classmethod
    def from_config(cls, cfg) -> "InstrumentSpec":
        i = cfg.instrument
        return cls(i.symbol, i.pip_size, i.contract_size, i.quote_to_account, i.min_lot,
                   i.lot_step, i.max_lot, i.min_stop_pips, i.leverage)

    def price_pnl(self, direction: str, lots: float, entry: float, exit_: float) -> float:
        diff = (exit_ - entry) if direction == "long" else (entry - exit_)
        return diff * lots * self.contract_size * self.quote_to_account


@dataclass
class Position:
    id: int
    symbol: str
    direction: str
    lots: float
    entry_time_ns: int
    entry_price: float
    sl: float
    tp: float
    risk_amount: float
    spread_cost: float
    slippage_cost: float
    meta: dict = field(default_factory=dict)


@dataclass
class ClosedTrade:
    id: int
    symbol: str
    direction: str
    lots: float
    entry_time_ns: int
    exit_time_ns: int
    entry_price: float
    exit_price: float
    sl: float
    tp: float
    pnl_net: float
    commission: float
    spread_cost: float
    slippage_cost: float
    risk_amount: float
    r_multiple: float
    exit_reason: str
    setup_tf: str
    session: str
    setup_key: str


class Portfolio:
    def __init__(self, spec: InstrumentSpec, initial_balance: float):
        self.spec = spec
        self.initial_balance = float(initial_balance)
        self.balance = float(initial_balance)
        self.positions: dict[int, Position] = {}
        self.closed: list[ClosedTrade] = []
        self._next_id = 1

    def open(self, **kw) -> Position:
        pos = Position(id=self._next_id, symbol=self.spec.symbol, **kw)
        self._next_id += 1
        self.positions[pos.id] = pos
        return pos

    def unrealized(self, bid: float, spread: float) -> float:
        """Mark open positions: longs at bid, shorts at ask (= bid + spread)."""
        total = 0.0
        for p in self.positions.values():
            px = bid if p.direction == "long" else bid + spread
            total += self.spec.price_pnl(p.direction, p.lots, p.entry_price, px)
        return total

    def equity(self, bid: float, spread: float) -> float:
        return self.balance + self.unrealized(bid, spread)

    def used_margin(self) -> float:
        s = self.spec
        return sum(p.lots * s.contract_size * p.entry_price * s.quote_to_account / s.leverage
                   for p in self.positions.values())

    def close(self, pos_id: int, exit_price: float, exit_time_ns: int, reason: str,
              commission_per_lot_per_side: float, exit_slippage_cost: float = 0.0) -> ClosedTrade:
        p = self.positions.pop(pos_id)
        gross = self.spec.price_pnl(p.direction, p.lots, p.entry_price, exit_price)
        commission = 2 * commission_per_lot_per_side * p.lots
        net = gross - commission
        slip = p.slippage_cost + exit_slippage_cost
        t = ClosedTrade(p.id, p.symbol, p.direction, p.lots, p.entry_time_ns, exit_time_ns,
                        p.entry_price, exit_price, p.sl, p.tp, net, commission, p.spread_cost, slip,
                        p.risk_amount, net / p.risk_amount if p.risk_amount > 0 else 0.0, reason,
                        p.meta.get("setup_tf", ""), p.meta.get("session", ""), p.meta.get("setup_key", ""))
        self.balance += net
        self.closed.append(t)
        return t
