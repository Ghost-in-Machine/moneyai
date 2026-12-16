"""MetaTrader 5 adapter. DISABLED BY DEFAULT.

Reference implementation: it has NOT been exercised against a real terminal by this project's
tests (they only verify the safety gates). Test on a demo account first. Credentials are read
from environment variables at connect time and are never logged or stored.
"""
from __future__ import annotations

from typing import Optional

from ..config import Config, ensure_live_execution_permitted
from ..logging_setup import get_logger, register_secret
from ..portfolio import ClosedTrade, Position
from .base import Bar, BrokerAdapter, OrderRequest, OrderResult


class MT5Broker(BrokerAdapter):
    name = "mt5"
    executes_real_orders = True

    def __init__(self, cfg: Config, *, cli_confirmed: bool = False, env=None):
        # Every opt-in is verified HERE, so constructing the adapter without them is impossible.
        ensure_live_execution_permitted(cfg, cli_confirmed=cli_confirmed, env=env)
        import os
        self._env = os.environ if env is None else env
        self.cfg = cfg
        self.symbol = cfg.instrument.symbol + cfg.execution.mt5.symbol_suffix
        self._mt5 = None
        self._known: dict[int, Position] = {}
        self.log = get_logger("ict_bot.mt5")

    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore
        except ImportError as e:
            raise RuntimeError("MetaTrader5 package not installed") from e
        names = self.cfg.execution.mt5.credentials_env
        login, password, server = (self._env[names[k]] for k in ("login", "password", "server"))
        for s in (login, password, server):
            register_secret(s)
        if not mt5.initialize(login=int(login), password=password, server=server):
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        info = mt5.account_info()
        is_demo = info is not None and info.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO
        if not is_demo and not self.cfg.execution.mt5.allow_real_account:
            mt5.shutdown()
            raise RuntimeError("connected account is not a demo account and "
                               "execution.mt5.allow_real_account is false")
        self._mt5 = mt5
        self.log.info("mt5 connected", extra={"ctx": {"demo": is_demo}})

    def disconnect(self) -> None:
        if self._mt5:
            self._mt5.shutdown()
            self._mt5 = None

    def submit_order(self, req: OrderRequest, bar: Bar) -> OrderResult:
        mt5 = self._mt5
        if mt5 is None:
            return OrderResult(False, "not_connected")
        tick = mt5.symbol_info_tick(self.symbol)
        long = req.direction == "long"
        request = {"action": mt5.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": req.lots,
                   "type": mt5.ORDER_TYPE_BUY if long else mt5.ORDER_TYPE_SELL,
                   "price": tick.ask if long else tick.bid, "sl": req.sl, "tp": req.tp,
                   "deviation": self.cfg.execution.mt5.deviation_points,
                   "magic": self.cfg.execution.mt5.magic_number, "comment": "ict_bot",
                   "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_IOC}
        res = mt5.order_send(request)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            return OrderResult(False, f"mt5_retcode_{getattr(res, 'retcode', 'none')}")
        pos = Position(res.order, self.symbol, req.direction, req.lots, bar.time_ns, res.price,
                       req.sl, req.tp, req.risk_amount, 0.0, 0.0, dict(req.meta))
        self._known[pos.id] = pos
        return OrderResult(True, "", res.price, pos.id)

    def close_position(self, pos_id: int, bar: Bar, reason: str, at: str = "open") -> Optional[ClosedTrade]:
        mt5 = self._mt5
        pos = self._known.get(pos_id)
        if mt5 is None or pos is None:
            return None
        tick = mt5.symbol_info_tick(self.symbol)
        long = pos.direction == "long"
        res = mt5.order_send({"action": mt5.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": pos.lots,
                              "type": mt5.ORDER_TYPE_SELL if long else mt5.ORDER_TYPE_BUY,
                              "position": pos_id, "price": tick.bid if long else tick.ask,
                              "deviation": self.cfg.execution.mt5.deviation_points,
                              "magic": self.cfg.execution.mt5.magic_number, "comment": f"ict_bot {reason}",
                              "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_IOC})
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            return None
        return self._reconcile_closed(pos, reason)

    def _reconcile_closed(self, pos: Position, reason: str) -> Optional[ClosedTrade]:
        mt5 = self._mt5
        deals = mt5.history_deals_get(position=pos.id) or []
        out = [d for d in deals if d.entry == mt5.DEAL_ENTRY_OUT]
        if not out:
            return None
        d = out[-1]
        pnl = sum(x.profit + x.commission + x.swap for x in deals)
        self._known.pop(pos.id, None)
        return ClosedTrade(pos.id, pos.symbol, pos.direction, pos.lots, pos.entry_time_ns,
                           int(d.time * 1e9), pos.entry_price, d.price, pos.sl, pos.tp, pnl, 0.0, 0.0, 0.0,
                           pos.risk_amount, pnl / pos.risk_amount if pos.risk_amount else 0.0, reason,
                           pos.meta.get("setup_tf", ""), pos.meta.get("session", ""), pos.meta.get("setup_key", ""))

    def process_bar(self, bar: Bar) -> list[ClosedTrade]:
        """Detect positions closed by the broker (SL/TP) and report them."""
        mt5 = self._mt5
        if mt5 is None:
            return []
        live = {p.ticket for p in (mt5.positions_get(symbol=self.symbol) or [])}
        out = []
        for pid, pos in list(self._known.items()):
            if pid not in live:
                t = self._reconcile_closed(pos, "broker_exit")
                if t:
                    out.append(t)
        return out

    def open_positions(self) -> list[Position]:
        return list(self._known.values())

    def equity(self, bar: Bar) -> float:
        info = self._mt5.account_info() if self._mt5 else None
        return float(info.equity) if info else 0.0

    def balance(self) -> float:
        info = self._mt5.account_info() if self._mt5 else None
        return float(info.balance) if info else 0.0
