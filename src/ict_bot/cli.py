"""Command line: ict-bot backtest | paper | report."""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import backtest, market_data, reporting
from .config import ConfigError, load_config
from .logging_setup import get_logger, setup_logging


def _data(cfg, args):
    if getattr(args, "demo", False):
        print("WARNING: using SYNTHETIC random-walk data. Results are meaningless.")
        return market_data.generate_synthetic_candles(days=args.demo_days)
    if cfg.data.source != "csv":
        raise ConfigError("backtest needs data.source: csv (historical file)")
    return market_data.load_csv(args.data or cfg.data.csv_path, timestamp_column=cfg.data.timestamp_column,
                                tz=cfg.data.timezone, start=cfg.data.start, end=cfg.data.end)


def _finish(cfg, res, frames, out_root, label):
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(out_root or cfg.run.output_dir) / f"{label}_{cfg.run.name}_{ts}"
    base = backtest.compute_baselines(cfg, frames, res.trades, seeds=cfg.report.baseline_seeds)
    rep = reporting.build_report(res.trades, res.equity, cfg.account.initial_balance, symbol=cfg.instrument.symbol,
                                 baselines=base, min_trades=cfg.report.min_trades,
                                 min_group_trades=cfg.report.min_group_trades,
                                 bootstrap_samples=cfg.report.bootstrap_samples,
                                 data_info=res.stats, run_name=run_dir.name)
    reporting.write_report(run_dir, rep, trades=res.trades, equity=res.equity, decisions=res.decisions,
                           rejections=res.rejections, config_snapshot=res.config_snapshot)
    m = rep["metrics"]
    print(f"\nRun directory: {run_dir}\nTrades: {m['n_trades']}  Net PnL: {m['net_pnl']:.2f} "
          f"({m['return_pct']:.2f}%)  Max DD: {m['max_drawdown_pct']:.2f}%")
    for w in rep["warnings"]:
        print(f"WARNING: {w}")
    return run_dir


def cmd_backtest(args) -> int:
    cfg = load_config(args.config)
    if cfg.execution.mode != "paper":
        raise ConfigError("backtests never execute orders: set execution.mode: paper")
    setup_logging(cfg.run.log_dir, cfg.run.log_level, console=False)
    for w in cfg.warnings:
        print(f"config warning: {w}")
    df = _data(cfg, args)
    frames, quality = backtest.prepare_frames(cfg, df)
    res = backtest.run_backtest(cfg, df, prepared=(frames, quality))
    _finish(cfg, res, frames, args.out, "backtest")
    return 0


def cmd_paper(args) -> int:
    cfg = load_config(args.config)
    setup_logging(cfg.run.log_dir, cfg.run.log_level, console=True)
    for w in cfg.warnings:
        print(f"config warning: {w}")
    if cfg.execution.mode == "mt5":
        print("LIVE EXECUTION REQUESTED: verifying all safety opt-ins ...")
    res = backtest.run_paper(cfg, cli_confirmed=args.enable_execution, max_bars=args.max_bars,
                             poll_seconds=args.poll_seconds)
    frames = None
    if cfg.data.source == "csv":
        df = _data(cfg, args)
        frames, _ = backtest.prepare_frames(cfg, df)
        _finish(cfg, res, frames, args.out, "paper")
    else:
        from pathlib import Path as P
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = P(args.out or cfg.run.output_dir) / f"paper_{cfg.run.name}_{ts}"
        rep = reporting.build_report(res.trades, res.equity, cfg.account.initial_balance,
                                     symbol=cfg.instrument.symbol, min_trades=cfg.report.min_trades,
                                     min_group_trades=cfg.report.min_group_trades, data_info=res.stats,
                                     run_name=run_dir.name)
        reporting.write_report(run_dir, rep, trades=res.trades, equity=res.equity, decisions=res.decisions,
                               rejections=res.rejections, config_snapshot=res.config_snapshot)
        print(f"Report written to {run_dir}")
    return 0


def cmd_report(args) -> int:
    rep = reporting.regenerate_report(args.run_dir)
    print(reporting.render_markdown(rep))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ict-bot", description="ICT 2022 research & paper-trading framework "
                                "(non-executing by default; no profitability claims).")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backtest", help="historical simulation")
    b.add_argument("--config", default="config/backtest.yaml")
    b.add_argument("--data", help="override data.csv_path")
    b.add_argument("--out", help="report root directory")
    b.add_argument("--demo", action="store_true", help="use synthetic random-walk data (smoke test only)")
    b.add_argument("--demo-days", type=int, default=40)
    b.set_defaults(func=cmd_backtest)
    q = sub.add_parser("paper", help="paper trading (replay CSV or poll MT5 market data)")
    q.add_argument("--config", default="config/paper_mt5.yaml")
    q.add_argument("--data", help="override data.csv_path (csv source)")
    q.add_argument("--out")
    q.add_argument("--max-bars", type=int)
    q.add_argument("--poll-seconds", type=float)
    q.add_argument("--enable-execution", action="store_true",
                   help="one of several opt-ins required before ANY live order can be sent")
    q.set_defaults(func=cmd_paper)
    r = sub.add_parser("report", help="regenerate a report from a run directory")
    r.add_argument("--run-dir", required=True)
    r.set_defaults(func=cmd_report)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        get_logger().error("fatal error", exc_info=True)
        print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
