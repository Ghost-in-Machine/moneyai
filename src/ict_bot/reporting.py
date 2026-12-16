"""Performance metrics, breakdowns, baseline comparison and report files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LIMITATIONS = [
    "Results come from a simulation with simplified costs (fixed spread/slippage, no swaps, "
    "no partial fills, no latency model); real execution will differ.",
    "The ICT 2022 model is interpreted via configurable parameters; no parameter set is "
    "'the' model, and rules may not match other practitioners' definitions.",
    "Parameters tuned on a sample and evaluated on the same sample are over-fitted; use "
    "out-of-sample or walk-forward data before drawing conclusions.",
    "Past or simulated performance does not indicate future results. This is not investment advice.",
]


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (np.isnan(o) or np.isinf(o)) else float(o)
    if isinstance(o, (pd.Timestamp, pd.Timedelta)):
        return str(o)
    return o


def _max_run(mask: np.ndarray) -> int:
    best = cur = 0
    for x in mask:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def compute_metrics(trades: pd.DataFrame, equity: pd.DataFrame, initial_balance: float) -> dict:
    n = len(trades)
    m: dict = {"n_trades": n, "initial_balance": initial_balance}
    if n:
        pnl = trades["pnl_net"].to_numpy(float)
        r = trades["r_multiple"].to_numpy(float)
        wins, losses = pnl[pnl > 0], pnl[pnl < 0]
        m.update({
            "wins": int((pnl > 0).sum()), "losses": int((pnl < 0).sum()),
            "breakeven": int((pnl == 0).sum()), "win_rate": float((pnl > 0).mean()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) else 0.0,
            "payoff_ratio": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else None,
            "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
            "expectancy_cash": float(pnl.mean()), "expectancy_r": float(r.mean()),
            "net_pnl": float(pnl.sum()), "largest_win": float(pnl.max()), "largest_loss": float(pnl.min()),
            "max_consecutive_losses": _max_run(pnl < 0),
            "avg_minutes_held": float(trades["minutes_held"].mean()) if "minutes_held" in trades else None,
            "total_costs": float((trades["commission"] + trades["spread_cost"] + trades["slippage_cost"]).sum()),
        })
    else:
        m.update({"wins": 0, "losses": 0, "win_rate": None, "expectancy_cash": None,
                  "expectancy_r": None, "net_pnl": 0.0, "profit_factor": None, "total_costs": 0.0})
    final = initial_balance + m["net_pnl"]
    m["final_balance"] = final
    m["return_pct"] = (final / initial_balance - 1) * 100
    if len(equity):
        eq = equity["equity"].to_numpy(float)
        peak = np.maximum.accumulate(eq)
        m["max_drawdown_pct"] = float((eq / peak - 1).min()) * 100
        m["max_drawdown_abs"] = float((eq - peak).min())
        t = pd.Series(equity["time"].to_numpy())
        # longest time between consecutive equity highs (i.e. underwater period measured to recovery)
        prev_peak = t.where(eq >= peak).ffill().shift(1).fillna(t.iloc[0])
        m["max_drawdown_duration_days"] = float((t - prev_peak).max().total_seconds() / 86400)
        m["period_days"] = float((t.iloc[-1] - t.iloc[0]).total_seconds() / 86400)
    else:
        m.update({"max_drawdown_pct": 0.0, "max_drawdown_abs": 0.0, "max_drawdown_duration_days": 0.0, "period_days": 0.0})
    return m


def r_distribution(trades: pd.DataFrame) -> dict:
    if not len(trades):
        return {}
    r = trades["r_multiple"].to_numpy(float)
    edges = [-np.inf, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, np.inf]
    labels = ["<-2R", "-2..-1.5", "-1.5..-1", "-1..-0.5", "-0.5..0", "0..0.5", "0.5..1", "1..1.5", "1.5..2", "2..3", ">3R"]
    counts, _ = np.histogram(r, bins=edges)
    return {"histogram": dict(zip(labels, counts.tolist())),
            "percentiles": {f"p{p}": float(np.percentile(r, p)) for p in (5, 25, 50, 75, 95)},
            "mean": float(r.mean()), "std": float(r.std(ddof=1)) if len(r) > 1 else None}


def bootstrap_expectancy_ci(r: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.10):
    if len(r) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(r, size=(n_boot, len(r)), replace=True).mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def breakdown(trades: pd.DataFrame, column: str, min_group: int = 30) -> list[dict]:
    if not len(trades) or column not in trades:
        return []
    rows = []
    for key, g in trades.groupby(column):
        pnl = g["pnl_net"]
        loss = pnl[pnl < 0].sum()
        rows.append({"group": str(key), "n_trades": int(len(g)), "win_rate": float((pnl > 0).mean()),
                     "expectancy_r": float(g["r_multiple"].mean()), "net_pnl": float(pnl.sum()),
                     "profit_factor": float(pnl[pnl > 0].sum() / abs(loss)) if loss < 0 else None,
                     "low_sample": bool(len(g) < min_group)})
    return rows


def build_report(trades: pd.DataFrame, equity: pd.DataFrame, initial_balance: float, *, symbol: str = "",
                 baselines: dict | None = None, min_trades: int = 100, min_group_trades: int = 30,
                 bootstrap_samples: int = 2000, data_info: dict | None = None, run_name: str = "") -> dict:
    m = compute_metrics(trades, equity, initial_balance)
    rep: dict = {"run_name": run_name, "symbol": symbol, "metrics": m, "r_distribution": r_distribution(trades),
                 "by_instrument": breakdown(trades, "symbol", min_group_trades),
                 "by_session": breakdown(trades, "session", min_group_trades),
                 "by_timeframe": breakdown(trades, "setup_tf", min_group_trades),
                 "by_direction": breakdown(trades, "direction", min_group_trades),
                 "by_exit_reason": breakdown(trades, "exit_reason", min_group_trades),
                 "baselines": baselines or {}, "data_info": data_info or {}, "limitations": LIMITATIONS}
    warns = []
    n = m["n_trades"]
    if n == 0:
        warns.append("No trades were generated; nothing can be concluded.")
    elif n < min_trades:
        warns.append(f"SAMPLE TOO SMALL: {n} trades (< {min_trades}). All statistics are unreliable.")
    if n >= 2:
        ci = bootstrap_expectancy_ci(trades["r_multiple"].to_numpy(float), bootstrap_samples)
        rep["expectancy_r_ci90"] = ci
        if ci and ci[0] <= 0 <= ci[1]:
            warns.append(f"Bootstrap 90% CI for expectancy ({ci[0]:.2f}R to {ci[1]:.2f}R) includes zero: "
                         "no evidence of a positive edge.")
    if m["period_days"] < 90:
        warns.append(f"Test period is only {m['period_days']:.0f} days; market regimes are not covered.")
    for key in ("by_session", "by_timeframe", "by_instrument"):
        if any(r["low_sample"] for r in rep[key]):
            warns.append(f"Some {key.replace('by_', '')} groups have < {min_group_trades} trades; ignore their statistics.")
    ro = rep["baselines"].get("random_entry")
    if ro and m["expectancy_r"] is not None and m["expectancy_r"] <= ro["expectancy_r_p95"]:
        warns.append("Strategy expectancy is not above the 95th percentile of the random-entry baseline: "
                     "not distinguishable from chance.")
    bh = rep["baselines"].get("buy_and_hold")
    if bh and m["return_pct"] < bh["return_pct"]:
        warns.append("Strategy return is below the buy-and-hold baseline (note: different risk profiles).")
    warns.append("No out-of-sample / walk-forward validation was performed.")
    rep["warnings"] = warns
    return _clean(rep)


def _fmt(v, p=2):
    return "n/a" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))


def _table(rows: list[dict]) -> str:
    if not rows:
        return "_no data_\n"
    out = ["| group | trades | win rate | expectancy (R) | net PnL | profit factor | note |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['group']} | {r['n_trades']} | {r['win_rate']:.0%} | {_fmt(r['expectancy_r'])} | "
                   f"{_fmt(r['net_pnl'])} | {_fmt(r['profit_factor'])} | {'LOW SAMPLE' if r['low_sample'] else ''} |")
    return "\n".join(out) + "\n"


def render_markdown(rep: dict) -> str:
    m = rep["metrics"]
    L = [f"# Backtest report: {rep.get('run_name', '')}", "", f"Instrument: **{rep.get('symbol', '')}**", ""]
    L += ["## Warnings", ""] + [f"- {w}" for w in rep["warnings"]] + ["", "## Summary", "",
          f"- Trades: **{m['n_trades']}** (wins {m['wins']}, losses {m['losses']})",
          f"- Win rate: {_fmt(m['win_rate'])}  | Expectancy: {_fmt(m['expectancy_cash'])} per trade / {_fmt(m['expectancy_r'])} R",
          f"- Profit factor: {_fmt(m.get('profit_factor'))}  | Payoff ratio: {_fmt(m.get('payoff_ratio'))}",
          f"- Net PnL: {_fmt(m['net_pnl'])} ({_fmt(m['return_pct'])}%)  | Total costs: {_fmt(m['total_costs'])}",
          f"- Max drawdown: {_fmt(m['max_drawdown_pct'])}% ({_fmt(m['max_drawdown_abs'])}); longest drawdown {_fmt(m['max_drawdown_duration_days'], 1)} days",
          f"- Max consecutive losses: {m.get('max_consecutive_losses', 0)}  | Period: {_fmt(m['period_days'], 1)} days"]
    ci = rep.get("expectancy_r_ci90")
    if ci:
        L.append(f"- Bootstrap 90% CI of expectancy: {ci[0]:.2f}R .. {ci[1]:.2f}R")
    L += ["", "## Win/loss distribution (R multiples)", ""]
    d = rep.get("r_distribution") or {}
    if d:
        L += ["| bucket | trades |", "|---|---|"] + [f"| {k} | {v} |" for k, v in d["histogram"].items()]
        L += ["", "Percentiles: " + ", ".join(f"{k}={v:.2f}" for k, v in d["percentiles"].items())]
    for title, key in (("By instrument", "by_instrument"), ("By session", "by_session"),
                       ("By setup timeframe", "by_timeframe"), ("By direction", "by_direction"),
                       ("By exit reason", "by_exit_reason")):
        L += ["", f"## {title}", "", _table(rep[key])]
    L += ["## Baselines", ""]
    bh = rep["baselines"].get("buy_and_hold")
    if bh:
        L.append(f"- Buy & hold: {bh['return_pct']:.2f}% (max drawdown {bh['max_drawdown_pct']:.2f}%). {bh['description']}")
    ro = rep["baselines"].get("random_entry")
    if ro:
        L.append(f"- Random entry ({ro['seeds']} seeds, ~{ro['median_trades']:.0f} trades): expectancy median "
                 f"{ro['expectancy_r_median']:.2f}R (5-95%: {ro['expectancy_r_p5']:.2f} .. {ro['expectancy_r_p95']:.2f}), "
                 f"return median {ro['return_pct_median']:.2f}% (5-95%: {ro['return_pct_p5']:.2f} .. {ro['return_pct_p95']:.2f}). {ro['description']}")
    if not bh and not ro:
        L.append("_none computed_")
    L += ["", "## Limitations", ""] + [f"- {x}" for x in rep["limitations"]]
    return "\n".join(L) + "\n"


def write_report(run_dir: str | Path, rep: dict, *, trades: pd.DataFrame, equity: pd.DataFrame,
                 decisions: pd.DataFrame, rejections: pd.DataFrame, config_snapshot: dict) -> Path:
    import yaml
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    trades.to_csv(d / "trades.csv", index=False)
    equity.to_csv(d / "equity.csv", index=False)
    decisions.to_csv(d / "decisions.csv", index=False)
    rejections.to_csv(d / "rejections.csv", index=False)
    (d / "summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (d / "summary.md").write_text(render_markdown(rep), encoding="utf-8")
    (d / "config_snapshot.yaml").write_text(yaml.safe_dump(config_snapshot, sort_keys=False), encoding="utf-8")
    return d


def regenerate_report(run_dir: str | Path) -> dict:
    """Recompute metrics from saved trades/equity (keeps baselines saved in summary.json)."""
    d = Path(run_dir)
    trades = pd.read_csv(d / "trades.csv", parse_dates=["entry_time", "exit_time"])
    equity = pd.read_csv(d / "equity.csv", parse_dates=["time"])
    old = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    ini = old.get("metrics", {}).get("initial_balance", float(equity["balance"].iloc[0]) if len(equity) else 10000.0)
    rep = build_report(trades, equity, ini, symbol=old.get("symbol", ""), baselines=old.get("baselines"),
                       data_info=old.get("data_info"), run_name=old.get("run_name", d.name))
    (d / "summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (d / "summary.md").write_text(render_markdown(rep), encoding="utf-8")
    return rep
