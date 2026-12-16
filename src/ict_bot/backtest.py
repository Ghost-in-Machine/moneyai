"""Historical simulation, shared strategy runner, baselines and the paper-trading loop.

One ``StrategyRunner`` drives both backtests and paper trading, so they share exactly the
same signal, risk and cost logic. Per closed 1m candle ``i`` (open time T, close time T+1m):

  1. an order queued at the previous close is submitted to the broker at candle i's OPEN
     (after risk re-checks), with spread, slippage, and possible rejection;
  2. open positions are flattened (risk/time stop) at the open, otherwise stop/target are
     checked against candle i (stop-first if both are reachable);
  3. equity is marked at the close; daily-loss / drawdown / kill switch are updated;
  4. a new signal is evaluated using ONLY data available at T+1m; if found, an order is queued
     for candle i+1's open.
"""
from __future__ import annotations

import time as _time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import market_data
from .candles import (Frame, apply_missing_policy, build_timeframes, validate_candles)
from .config import Config, ensure_live_execution_permitted
from .execution.base import Bar, BrokerAdapter, OrderRequest
from .execution.paper import CostModel, PaperBroker
from .logging_setup import get_logger
from .portfolio import InstrumentSpec, Portfolio
from .risk import RiskManager, RiskParams
from .signals import ConfluenceEngine, Decision, SessionParams, Signal, session_allowed, session_name


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.DataFrame
    decisions: pd.DataFrame
    rejections: pd.DataFrame
    stats: dict
    config_snapshot: dict


def prepare_frames(cfg: Config, df: pd.DataFrame) -> tuple[dict[str, Frame], dict]:
    """Validate -> apply missing-data policy -> resample every configured timeframe."""
    d = cfg.data
    clean, vrep = validate_candles(df, base_tf=d.base_timeframe, invalid_row_policy=d.invalid_row_policy,
                                   duplicate_policy=d.duplicate_policy)
    filled, mrep = apply_missing_policy(clean, policy=d.missing_data_policy, base_tf=d.base_timeframe,
                                        max_ffill_bars=d.max_ffill_bars,
                                        market_closed_gap_minutes=d.market_closed_gap_minutes)
    tfs = list(cfg.timeframes.bias) + list(cfg.timeframes.setup)
    frames = build_timeframes(filled, tfs, base_tf=d.base_timeframe, offset=d.htf_offset,
                              min_coverage=d.min_bar_coverage)
    quality = {"validation": vrep, "missing_data": mrep,
               "bars": {tf: len(f) for tf, f in frames.items()}}
    return frames, quality


class StrategyRunner:
    def __init__(self, cfg: Config, frames: dict[str, Frame], broker: BrokerAdapter,
                 risk: RiskManager, source, spec: InstrumentSpec):
        self.cfg, self.broker, self.risk, self.src, self.spec = cfg, broker, risk, source, spec
        self.frames = frames
        self.f1 = frames[cfg.timeframes.trigger]
        self.pending: Optional[OrderRequest] = None
        self.trades: list = []
        self.equity_rows: list = []
        self.decision_rows: list = []
        self.rejection_rows: list = []
        self.costs = CostModel.from_config(cfg)
        self.log = get_logger("ict_bot.runner")
        self.max_hold = cfg.risk.max_hold_minutes
        self.last_bar: Optional[Bar] = None

    def rebind(self, frames: dict[str, Frame]) -> None:
        self.frames, self.f1 = frames, frames[self.cfg.timeframes.trigger]
        if hasattr(self.src, "rebind"):
            self.src.rebind(frames)

    def _spread(self, i: int) -> float:
        if self.costs.use_data_spread and self.f1.spread is not None and np.isfinite(self.f1.spread[i]):
            return float(self.f1.spread[i])
        return self.costs.spread_pips * self.spec.pip_size

    def _reject(self, now_ns: int, reason: str, direction: str = "", key: str = "") -> None:
        self.rejection_rows.append({"time_ns": now_ns, "direction": direction, "setup_key": key, "reason": reason})
        self.log.info("order rejected", extra={"ctx": {"reason": reason, "direction": direction}})

    def step(self, i: int) -> None:
        f = self.f1
        bar = Bar(int(f.t[i]), float(f.o[i]), float(f.h[i]), float(f.l[i]), float(f.c[i]), self._spread(i))
        self.last_bar = bar
        now = bar.close_time_ns
        closed = []
        if self.pending is not None:
            req, self.pending = self.pending, None
            ok, why = self.risk.can_open(len(self.broker.open_positions()), now)
            if not ok:
                self._reject(now, why, req.direction, req.meta.get("setup_key", ""))
            else:
                res = self.broker.submit_order(req, bar)
                if not res.accepted:
                    self._reject(now, res.reason, req.direction, req.meta.get("setup_key", ""))
        if self.broker.open_positions():
            if self.risk.should_flatten():
                for p in self.broker.open_positions():
                    t = self.broker.close_position(p.id, bar, "risk_flatten")
                    if t:
                        closed.append(t)
            else:
                if self.max_hold:
                    for p in self.broker.open_positions():
                        if bar.time_ns - p.entry_time_ns >= self.max_hold * 60_000_000_000:
                            t = self.broker.close_position(p.id, bar, "time_stop")
                            if t:
                                closed.append(t)
                closed.extend(self.broker.process_bar(bar))
        elif self.broker.executes_real_orders:
            closed.extend(self.broker.process_bar(bar))
        for t in closed:
            self.risk.on_trade_closed(t.pnl_net, t.lots, now)
            self.trades.append(t)
            self.log.info("trade closed", extra={"ctx": {"dir": t.direction, "pnl": round(t.pnl_net, 2),
                                                          "reason": t.exit_reason}})
        equity = self.broker.equity(bar)
        self.equity_rows.append((now, equity, self.broker.balance()))
        self.risk.on_bar_close(now, equity)
        ok, _ = self.risk.can_open(len(self.broker.open_positions()), now)
        if self.pending is None and ok:
            dec = self.src.evaluate(now, i)
            if dec.fresh or dec.stage in ("trigger", "signal", "used"):
                self._record_decision(dec)
            if dec.signal is not None:
                self._queue_order(dec.signal, bar)

    def _record_decision(self, d: Decision) -> None:
        self.decision_rows.append({
            "time_ns": d.time_ns, "stage": d.stage, "signal": d.signal is not None,
            "setup_key": d.setup_key,
            "passed": "|".join(c.name for c in d.checks if c.passed is True),
            "failed": "|".join(c.name for c in d.checks if c.passed is False),
            "skipped": "|".join(c.name for c in d.checks if c.passed is None),
            "detail": " ; ".join(f"{c.name}: {c.detail}" for c in d.checks if c.detail)[:600]})

    def _queue_order(self, s: Signal, bar: Bar) -> None:
        self.src.mark_used(s.setup_key)             # one attempt per setup, accepted or not
        stop, tp, why = self.risk.build_exit_levels(s.direction, s.ref_price, s.leg_extreme,
                                                    s.fvg_far_edge, s.stop_price)
        if stop is None:
            self._reject(bar.close_time_ns, why, s.direction, s.setup_key)
            return
        entry_est = s.ref_price + (bar.spread if s.direction == "long" else 0.0)
        sz = self.risk.size(self.broker.balance(), entry_est, stop)
        if sz.lots <= 0:
            self._reject(bar.close_time_ns, sz.reason, s.direction, s.setup_key)
            return
        self.pending = OrderRequest(s.direction, sz.lots, stop, tp, s.ref_price, sz.risk_amount,
                                    {"setup_tf": s.setup_tf, "session": s.session, "setup_key": s.setup_key})
        self.log.info("signal", extra={"ctx": {"dir": s.direction, "tf": s.setup_tf, "lots": sz.lots,
                                                "stop": stop, "tp": tp}})

    def finish(self) -> None:
        """Close anything still open at the last candle's close."""
        if self.last_bar is None:
            return
        for p in self.broker.open_positions():
            t = self.broker.close_position(p.id, self.last_bar, "end_of_data", at="close")
            if t:
                self.risk.on_trade_closed(t.pnl_net, t.lots, self.last_bar.close_time_ns)
                self.trades.append(t)

    def result(self, stats: Optional[dict] = None) -> BacktestResult:
        ts = lambda ns: pd.to_datetime(ns, unit="ns", utc=True)
        tr = pd.DataFrame([asdict(t) for t in self.trades])
        if len(tr):
            tr["entry_time"], tr["exit_time"] = ts(tr.pop("entry_time_ns")), ts(tr.pop("exit_time_ns"))
            tr["minutes_held"] = (tr["exit_time"] - tr["entry_time"]).dt.total_seconds() / 60
            lead = ["id", "symbol", "direction", "entry_time", "exit_time"]
            tr = tr[lead + [c for c in tr.columns if c not in lead]]
        else:
            tr = pd.DataFrame(columns=["id", "symbol", "direction", "entry_time", "exit_time", "lots",
                                       "entry_price", "exit_price", "sl", "tp", "pnl_net", "commission",
                                       "spread_cost", "slippage_cost", "risk_amount", "r_multiple",
                                       "exit_reason", "setup_tf", "session", "setup_key", "minutes_held"])
        eq = pd.DataFrame(self.equity_rows, columns=["time", "equity", "balance"])
        eq["time"] = ts(eq["time"])
        dec = pd.DataFrame(self.decision_rows)
        if len(dec):
            dec["time"] = ts(dec.pop("time_ns"))
        rej = pd.DataFrame(self.rejection_rows)
        if len(rej):
            rej["time"] = ts(rej.pop("time_ns"))
        st = dict(stats or {})
        st["stage_counts"] = dict(getattr(self.src, "stage_counts", {}))
        st["kill_switch"] = self.risk.kill_reason
        return BacktestResult(tr, eq, dec, rej, st, self.cfg.snapshot())


def _build_runner(cfg: Config, frames, source_factory=None, seed: Optional[int] = None,
                  broker: Optional[BrokerAdapter] = None, check_kill_file: bool = False):
    spec = InstrumentSpec.from_config(cfg)
    if broker is None:
        pf = Portfolio(spec, cfg.account.initial_balance)
        broker = PaperBroker(pf, CostModel.from_config(cfg),
                             np.random.default_rng(cfg.run.seed if seed is None else seed))
    risk = RiskManager(RiskParams.from_config(cfg), spec, cfg.account.initial_balance, check_kill_file)
    src = source_factory(cfg, frames) if source_factory else ConfluenceEngine(cfg, frames)
    return StrategyRunner(cfg, frames, broker, risk, src, spec)


def run_backtest(cfg: Config, df1m: pd.DataFrame, *, source_factory=None, seed: Optional[int] = None,
                 prepared: Optional[tuple] = None) -> BacktestResult:
    frames, quality = prepared if prepared else prepare_frames(cfg, df1m)
    runner = _build_runner(cfg, frames, source_factory, seed)
    for i in range(len(runner.f1)):
        runner.step(i)
    runner.finish()
    return runner.result({"data_quality": quality, "bars_1m": len(runner.f1)})


# ----------------------------------------------------------------------------- baselines
class RandomSignalSource:
    """Baseline: random direction at random eligible (in-session) 1m candles, with stop
    distances sampled from the strategy's own trades and the same RR, sizing, costs and risk."""

    def __init__(self, cfg: Config, frames: dict[str, Frame], n_target: int, stop_pips: np.ndarray, seed: int):
        self.rng = np.random.default_rng(seed)
        f1 = frames[cfg.timeframes.trigger]
        sess = SessionParams.from_config(cfg)
        elig = np.array([session_allowed(int(a), sess)[0] for a in f1.avail])
        idx = np.nonzero(elig)[0]
        k = min(len(idx), 2 * n_target)
        self.entries = set(self.rng.choice(idx, size=k, replace=False).tolist()) if k else set()
        self.f1, self.stop_pips, self.pip, self.sess = f1, stop_pips, cfg.instrument.pip_size, sess
        self.stage_counts: dict = {}

    def mark_used(self, key: str) -> None:
        pass

    def evaluate(self, now_ns: int, pos: int) -> Decision:
        if pos not in self.entries:
            return Decision(now_ns, "session", None, [])
        direction = "long" if self.rng.random() < 0.5 else "short"
        dist = float(self.rng.choice(self.stop_pips)) * self.pip
        ref = float(self.f1.c[pos])
        stop = ref - dist if direction == "long" else ref + dist
        sig = Signal(now_ns, direction, "random", f"rand|{pos}", ref, stop, stop, ref, ref, ref, ref,
                     session_name(now_ns, self.sess), stop)
        return Decision(now_ns, "signal", sig, [])


def compute_baselines(cfg: Config, frames, trades: pd.DataFrame, *, seeds: int) -> dict:
    from .reporting import compute_metrics
    f1 = frames[cfg.timeframes.trigger]
    out: dict = {}
    c = f1.c
    peak = np.maximum.accumulate(c)
    out["buy_and_hold"] = {
        "description": "Unlevered long from first to last 1m close (price return only; no costs).",
        "return_pct": float(c[-1] / c[0] - 1) * 100 if len(c) > 1 else 0.0,
        "max_drawdown_pct": float((c / peak - 1).min()) * 100 if len(c) else 0.0}
    if len(trades) and seeds > 0:
        stops = (trades["entry_price"] - trades["sl"]).abs().to_numpy() / cfg.instrument.pip_size
        runs = []
        for s in range(seeds):
            res = run_backtest(cfg, None, seed=1000 + s, prepared=(frames, {}),
                               source_factory=lambda c_, f_, s=s: RandomSignalSource(c_, f_, len(trades), stops, 5000 + s))
            m = compute_metrics(res.trades, res.equity, cfg.account.initial_balance)
            runs.append((m["n_trades"], m["expectancy_r"], m["return_pct"]))
        arr = np.array(runs, dtype=float)
        out["random_entry"] = {
            "description": "Random in-session entries/directions with the strategy's stop-distance "
                           "distribution, same RR, sizing, costs and risk limits.",
            "seeds": seeds, "median_trades": float(np.median(arr[:, 0])),
            "expectancy_r_median": float(np.median(arr[:, 1])),
            "expectancy_r_p5": float(np.percentile(arr[:, 1], 5)),
            "expectancy_r_p95": float(np.percentile(arr[:, 1], 95)),
            "return_pct_median": float(np.median(arr[:, 2])),
            "return_pct_p5": float(np.percentile(arr[:, 2], 5)),
            "return_pct_p95": float(np.percentile(arr[:, 2], 95))}
    return out


# ----------------------------------------------------------------------------- paper loop
def run_paper(cfg: Config, *, cli_confirmed: bool = False, max_bars: Optional[int] = None,
              poll_seconds: Optional[float] = None, df_replay: Optional[pd.DataFrame] = None) -> BacktestResult:
    """Paper trading. Source 'csv' replays history candle by candle (same code path as live);
    source 'mt5' polls closed 1m candles from a connected terminal. Orders go to the simulated
    broker unless execution.mode == 'mt5' AND every live-execution opt-in is present."""
    log = get_logger("ict_bot.paper")
    broker: Optional[BrokerAdapter] = None
    if cfg.execution.mode == "mt5":
        ensure_live_execution_permitted(cfg, cli_confirmed=cli_confirmed)
        from .execution.mt5 import MT5Broker
        broker = MT5Broker(cfg, cli_confirmed=cli_confirmed)
        broker.connect()
    if cfg.data.source == "csv" or df_replay is not None:
        df = df_replay if df_replay is not None else market_data.load_csv(
            cfg.data.csv_path, timestamp_column=cfg.data.timestamp_column, tz=cfg.data.timezone,
            start=cfg.data.start, end=cfg.data.end)
        frames, quality = prepare_frames(cfg, df)
        runner = _build_runner(cfg, frames, broker=broker, check_kill_file=True)
        n = len(runner.f1) if max_bars is None else min(max_bars, len(runner.f1))
        for i in range(n):
            runner.step(i)
        runner.finish()
        return runner.result({"data_quality": quality, "mode": "paper-replay", "bars_1m": n})
    md = market_data.MT5MarketData(cfg.instrument.symbol, cfg.data.mt5.server_utc_offset_hours,
                                   cfg.data.mt5.history_bars)
    md.connect()
    runner, last_t, processed = None, None, 0
    poll = poll_seconds if poll_seconds is not None else cfg.data.mt5.poll_seconds
    try:
        while max_bars is None or processed < max_bars:
            frames, quality = prepare_frames(cfg, md.fetch_recent())
            f1 = frames[cfg.timeframes.trigger]
            if runner is None:
                runner = _build_runner(cfg, frames, broker=broker, check_kill_file=True)
                last_t = int(f1.t[-1])          # warm-up only: never trade stale history
                log.info("paper trading started", extra={"ctx": {"symbol": cfg.instrument.symbol}})
            else:
                runner.rebind(frames)
                for i in np.nonzero(f1.t > last_t)[0]:
                    runner.step(int(i))
                    last_t, processed = int(f1.t[i]), processed + 1
                    if runner.risk.killed:
                        log.warning("kill switch tripped", extra={"ctx": {"reason": runner.risk.kill_reason}})
            _time.sleep(poll)
    except KeyboardInterrupt:
        log.info("interrupted by operator")
    finally:
        md.close()
        if broker is not None:
            broker.disconnect()
    assert runner is not None
    return runner.result({"mode": "paper-live", "bars_1m": processed})
