"""Position sizing, loss limits, position limit and latched kill switch."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from .portfolio import InstrumentSpec


@dataclass(frozen=True)
class RiskParams:
    risk_per_trade: float = 0.005
    max_daily_loss: float = 0.02
    max_open_positions: int = 1
    stop_mode: str = "leg_extreme"
    stop_buffer_pips: float = 0.5
    max_stop_pips: float = 30.0
    take_profit_rr: float = 2.0
    max_hold_minutes: Optional[int] = 480
    day_timezone: str = "UTC"
    flatten_on_daily_limit: bool = True
    kill_file: str = "KILL_SWITCH"
    kill_max_drawdown: float = 0.10
    kill_max_consecutive_losses: int = 6

    @classmethod
    def from_config(cls, cfg) -> "RiskParams":
        r = cfg.risk
        return cls(r.risk_per_trade, r.max_daily_loss, r.max_open_positions, r.stop_mode,
                   r.stop_buffer_pips, r.max_stop_pips, r.take_profit_rr, r.max_hold_minutes,
                   r.day_timezone, r.flatten_on_daily_limit, r.kill_switch.file,
                   r.kill_switch.max_drawdown, r.kill_switch.max_consecutive_losses)


@dataclass(frozen=True)
class SizeResult:
    lots: float
    risk_amount: float
    reason: str = ""


class RiskManager:
    """Pre-trade and portfolio-level risk controls.

    * Sizing risks ``risk_per_trade`` of CURRENT balance; after a losing trade the lot size is
      additionally capped at the previous trade's lots, so size never rises to recover losses.
    * Daily loss: equity falling ``max_daily_loss`` below the day's starting equity blocks new
      trades until the next day (and optionally flattens).
    * Kill switch (latched): manual file, max drawdown from peak, or consecutive losses. Only an
      explicit ``reset_kill_switch()`` call (never made by this code base) clears it.
    """

    def __init__(self, params: RiskParams, spec: InstrumentSpec, initial_balance: float,
                 check_kill_file: bool = False):
        self.p, self.spec = params, spec
        self.check_kill_file = check_kill_file
        self.peak_equity = initial_balance
        self.day_key: Optional[str] = None
        self.day_start_equity = initial_balance
        self.daily_halt = False
        self.kill_reason: Optional[str] = None
        self.consecutive_losses = 0
        self.last_lots: Optional[float] = None
        self.last_was_loss = False

    # ---- state ---------------------------------------------------------------------
    @property
    def killed(self) -> bool:
        return self.kill_reason is not None

    def trip_kill_switch(self, reason: str) -> None:
        if self.kill_reason is None:
            self.kill_reason = reason

    def reset_kill_switch(self) -> None:
        """Manual operator action; never called automatically."""
        self.kill_reason = None
        self.consecutive_losses = 0

    def _day(self, now_ns: int) -> str:
        return datetime.fromtimestamp(now_ns / 1e9, tz=ZoneInfo(self.p.day_timezone)).strftime("%Y-%m-%d")

    def on_bar_close(self, now_ns: int, equity: float) -> None:
        day = self._day(now_ns)
        if day != self.day_key:
            self.day_key, self.day_start_equity, self.daily_halt = day, equity, False
        self.peak_equity = max(self.peak_equity, equity)
        if self.day_start_equity > 0 and equity - self.day_start_equity <= -self.p.max_daily_loss * self.day_start_equity:
            self.daily_halt = True
        if self.peak_equity > 0 and (self.peak_equity - equity) / self.peak_equity >= self.p.kill_max_drawdown:
            self.trip_kill_switch(f"max drawdown {self.p.kill_max_drawdown:.1%} reached")
        if self.check_kill_file and Path(self.p.kill_file).exists():
            self.trip_kill_switch(f"kill-switch file {self.p.kill_file} present")

    def on_trade_closed(self, pnl: float, lots: float, now_ns: int) -> None:
        self.last_lots = lots
        self.last_was_loss = pnl < 0
        self.consecutive_losses = self.consecutive_losses + 1 if pnl < 0 else 0
        if self.consecutive_losses >= self.p.kill_max_consecutive_losses:
            self.trip_kill_switch(f"{self.consecutive_losses} consecutive losses")

    def can_open(self, open_positions: int, now_ns: int) -> tuple[bool, str]:
        if self.killed:
            return False, f"kill_switch: {self.kill_reason}"
        if self.daily_halt:
            return False, "daily_loss_limit"
        if open_positions >= self.p.max_open_positions:
            return False, "max_open_positions"
        return True, ""

    def should_flatten(self) -> bool:
        return self.killed or (self.daily_halt and self.p.flatten_on_daily_limit)

    # ---- sizing and exits ----------------------------------------------------------
    def size(self, balance: float, entry: float, stop: float) -> SizeResult:
        dist = abs(entry - stop)
        if dist <= 0 or balance <= 0:
            return SizeResult(0.0, 0.0, "invalid_stop_or_balance")
        risk_amount = balance * self.p.risk_per_trade
        per_lot = dist * self.spec.contract_size * self.spec.quote_to_account
        lots = risk_amount / per_lot
        if self.last_was_loss and self.last_lots is not None:
            lots = min(lots, self.last_lots)            # never size up after a loss
        lots = min(lots, self.spec.max_lot)
        step = self.spec.lot_step
        lots = math.floor(lots / step + 1e-9) * step
        lots = round(lots, 8)
        if lots < self.spec.min_lot:
            return SizeResult(0.0, risk_amount, "below_min_lot")
        return SizeResult(lots, lots * per_lot, "")

    def build_exit_levels(self, direction: str, ref: float, leg_extreme: float, fvg_far_edge: float,
                          stop_override: Optional[float] = None) -> tuple[Optional[float], Optional[float], str]:
        """Returns (stop, take_profit, reason). Stop is mandatory; TP = RR x stop distance."""
        pip = self.spec.pip_size
        buf = self.p.stop_buffer_pips * pip
        if stop_override is not None:
            stop = stop_override
        else:
            base = leg_extreme if self.p.stop_mode == "leg_extreme" else fvg_far_edge
            stop = base - buf if direction == "long" else base + buf
        dist = (ref - stop) if direction == "long" else (stop - ref)
        if dist <= 0:
            return None, None, "stop_on_wrong_side"
        dist_pips = dist / pip
        if dist_pips < self.spec.min_stop_pips:
            return None, None, f"stop_too_close ({dist_pips:.1f} pips)"
        if dist_pips > self.p.max_stop_pips:
            return None, None, f"stop_too_wide ({dist_pips:.1f} pips > {self.p.max_stop_pips})"
        tp = ref + self.p.take_profit_rr * dist if direction == "long" else ref - self.p.take_profit_rr * dist
        return stop, tp, ""
