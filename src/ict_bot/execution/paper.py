"""Simulated broker: the default execution mode (also drives backtests)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..portfolio import ClosedTrade, InstrumentSpec, Portfolio, Position
from .base import Bar, BrokerAdapter, OrderRequest, OrderResult


@dataclass(frozen=True)
class CostModel:
    spread_pips: float = 1.0
    slippage_pips: float = 0.5
    commission_per_lot_per_side: float = 3.5
    reject_probability: float = 0.01
    max_spread_pips: float = 3.0
    use_data_spread: bool = False

    @classmethod
    def from_config(cls, cfg) -> "CostModel":
        k = cfg.costs
        return cls(k.spread_pips, k.slippage_pips, k.commission_per_lot_per_side,
                   k.reject_probability, k.max_spread_pips, cfg.data.use_data_spread)


def check_exit(direction: str, sl: float, tp: float, o: float, h: float, l: float,
               spread: float, slip: float) -> Optional[tuple[float, str]]:
    """Intrabar exit logic on BID candles with a constant spread. Conservative: if stop and
    target are both reachable inside one candle the STOP is assumed to hit first. Stops fill
    with adverse slippage and gap through to the open; targets fill at the limit (or better).
    Longs exit at bid; shorts exit at ask = bid + spread."""
    if direction == "long":
        if l <= sl:
            return min(o, sl) - slip, "stop_loss"
        if h >= tp:
            return max(o, tp), "take_profit"
    else:
        if h + spread >= sl:
            return max(o + spread, sl) + slip, "stop_loss"
        if l + spread <= tp:
            return min(o + spread, tp), "take_profit"
    return None


class PaperBroker(BrokerAdapter):
    name = "paper"
    executes_real_orders = False

    def __init__(self, portfolio: Portfolio, costs: CostModel, rng: Optional[np.random.Generator] = None):
        self.pf, self.costs = portfolio, costs
        self.spec: InstrumentSpec = portfolio.spec
        self.rng = rng or np.random.default_rng(0)

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def submit_order(self, req: OrderRequest, bar: Bar) -> OrderResult:
        spec, k = self.spec, self.costs
        if k.reject_probability > 0 and self.rng.random() < k.reject_probability:
            return OrderResult(False, "broker_random_reject")
        if bar.spread > k.max_spread_pips * spec.pip_size + 1e-12:
            return OrderResult(False, "spread_too_wide")
        slip = k.slippage_pips * spec.pip_size
        long = req.direction == "long"
        fill = bar.open + bar.spread + slip if long else bar.open - slip
        if (long and req.sl >= fill) or (not long and req.sl <= fill):
            return OrderResult(False, "stop_on_wrong_side_of_fill")
        if abs(fill - req.sl) < spec.min_stop_pips * spec.pip_size:
            return OrderResult(False, "stop_too_close_at_fill")
        margin = req.lots * spec.contract_size * fill * spec.quote_to_account / spec.leverage
        free = self.pf.equity(bar.open, bar.spread) - self.pf.used_margin()
        if margin > free:
            return OrderResult(False, "insufficient_margin")
        units = req.lots * spec.contract_size * spec.quote_to_account
        pos = self.pf.open(direction=req.direction, lots=req.lots, entry_time_ns=bar.time_ns,
                           entry_price=fill, sl=req.sl, tp=req.tp, risk_amount=req.risk_amount,
                           spread_cost=bar.spread * units if long else 0.0,
                           slippage_cost=slip * units, meta=dict(req.meta))
        return OrderResult(True, "", fill, pos.id)

    def _exit_costs(self, p: Position, bar: Bar, reason: str) -> tuple[float, float]:
        units = p.lots * self.spec.contract_size * self.spec.quote_to_account
        slip = self.costs.slippage_pips * self.spec.pip_size
        spread_cost = bar.spread * units if p.direction == "short" else 0.0
        return spread_cost, (slip * units if reason != "take_profit" else 0.0)

    def close_position(self, pos_id: int, bar: Bar, reason: str, at: str = "open") -> Optional[ClosedTrade]:
        p = self.pf.positions.get(pos_id)
        if p is None:
            return None
        ref = bar.open if at == "open" else bar.close
        slip = self.costs.slippage_pips * self.spec.pip_size
        px = ref - slip if p.direction == "long" else ref + bar.spread + slip
        t_ns = bar.time_ns if at == "open" else bar.close_time_ns
        sc, sl_cost = self._exit_costs(p, bar, reason)
        p.spread_cost += sc
        return self.pf.close(pos_id, px, t_ns, reason, self.costs.commission_per_lot_per_side, sl_cost)

    def process_bar(self, bar: Bar) -> list[ClosedTrade]:
        out = []
        slip = self.costs.slippage_pips * self.spec.pip_size
        for p in list(self.pf.positions.values()):
            res = check_exit(p.direction, p.sl, p.tp, bar.open, bar.high, bar.low, bar.spread, slip)
            if res is None:
                continue
            px, reason = res
            sc, sl_cost = self._exit_costs(p, bar, reason)
            p.spread_cost += sc
            out.append(self.pf.close(p.id, px, bar.close_time_ns, reason,
                                     self.costs.commission_per_lot_per_side, sl_cost))
        return out

    def open_positions(self) -> list[Position]:
        return list(self.pf.positions.values())

    def equity(self, bar: Bar) -> float:
        return self.pf.equity(bar.close, bar.spread)

    def balance(self) -> float:
        return self.pf.balance
