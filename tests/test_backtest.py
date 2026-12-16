import numpy as np
import pandas as pd

from helpers import deep_update, loose_cfg
from ict_bot import backtest, reporting
from ict_bot.config import Config
from ict_bot.execution.base import Bar, OrderRequest
from ict_bot.execution.paper import CostModel, PaperBroker, check_exit
from ict_bot.market_data import generate_synthetic_candles
from ict_bot.portfolio import InstrumentSpec, Portfolio

PIP = 0.0001
DF = generate_synthetic_candles(days=40, seed=7)
CFG = loose_cfg()
RES = backtest.run_backtest(CFG, DF)


# ---- cost / fill model (unit level) ----------------------------------------------------
def broker(**cost):
    spec = InstrumentSpec()
    c = dict(spread_pips=1.0, slippage_pips=0.5, commission_per_lot_per_side=3.5, reject_probability=0.0)
    c.update(cost)
    return PaperBroker(Portfolio(spec, 10_000.0), CostModel(**c), np.random.default_rng(0))


def bar(o, h, l, c, spread=1.0 * PIP, t=0):
    return Bar(t, o, h, l, c, spread)


def req(direction="long", lots=1.0, sl=1.0990, tp=1.1020):
    return OrderRequest(direction, lots, sl, tp, 1.1000, 100.0, {"setup_tf": "5min", "session": "london"})


def test_long_entry_pays_spread_and_slippage():
    b = broker()
    r = b.submit_order(req("long"), bar(1.1000, 1.1005, 1.0998, 1.1002))
    assert r.accepted and abs(r.fill_price - (1.1000 + 1.0 * PIP + 0.5 * PIP)) < 1e-9


def test_short_entry_fills_at_bid_minus_slippage():
    b = broker()
    r = b.submit_order(req("short", sl=1.1010, tp=1.0980), bar(1.1000, 1.1005, 1.0998, 1.1002))
    assert abs(r.fill_price - (1.1000 - 0.5 * PIP)) < 1e-9


def test_stop_and_target_in_same_bar_stop_wins():
    res = check_exit("long", 1.0990, 1.1020, 1.1000, 1.1030, 1.0985, 1 * PIP, 0.5 * PIP)
    assert res[1] == "stop_loss"
    res = check_exit("short", 1.1010, 1.0980, 1.1000, 1.1015, 1.0975, 1 * PIP, 0.5 * PIP)
    assert res[1] == "stop_loss"


def test_stop_gap_fills_at_open_with_slippage_and_target_at_limit():
    px, why = check_exit("long", 1.0990, 1.1020, 1.0980, 1.0985, 1.0975, PIP, 0.5 * PIP)
    assert why == "stop_loss" and abs(px - (1.0980 - 0.5 * PIP)) < 1e-9
    px, why = check_exit("long", 1.0990, 1.1020, 1.1000, 1.1025, 1.0995, PIP, 0.5 * PIP)
    assert why == "take_profit" and px == 1.1020
    assert check_exit("long", 1.0990, 1.1020, 1.1000, 1.1010, 1.0995, PIP, 0.5 * PIP) is None


def test_short_exits_use_ask_price():
    # bid high 1.1009 + spread 1 pip = ask 1.1010 touches the stop although bid never did
    res = check_exit("short", 1.1010, 1.0980, 1.1000, 1.1009, 1.0995, PIP, 0.5 * PIP)
    assert res is not None and res[1] == "stop_loss"


def test_commission_is_charged_both_sides_and_pnl_reconciles():
    b = broker(spread_pips=0.0, slippage_pips=0.0, commission_per_lot_per_side=3.5)
    b.submit_order(req("long", lots=1.0, sl=1.0990, tp=1.1010), bar(1.1000, 1.1002, 1.0999, 1.1001, spread=0.0))
    t = b.process_bar(bar(1.1001, 1.1012, 1.1000, 1.1010, spread=0.0, t=60 * 10**9))[0]
    assert t.exit_reason == "take_profit" and abs(t.commission - 7.0) < 1e-9
    assert abs(t.pnl_net - (0.0010 * 100_000 - 7.0)) < 1e-6 and abs(b.balance() - (10_000 + t.pnl_net)) < 1e-9


def test_rejections_random_spread_margin_stop():
    b = broker(reject_probability=0.5)
    outs = [b.submit_order(req(lots=0.01), bar(1.1, 1.1, 1.1, 1.1)).reason for _ in range(40)]
    assert "broker_random_reject" in outs
    assert broker().submit_order(req(), bar(1.1, 1.1, 1.1, 1.1, spread=5 * PIP)).reason == "spread_too_wide"
    assert broker().submit_order(req(lots=50), bar(1.1, 1.1, 1.1, 1.1)).reason == "insufficient_margin"
    assert broker().submit_order(req(sl=1.0999), bar(1.1, 1.1, 1.1, 1.1)).reason == "stop_too_close_at_fill"
    assert broker().submit_order(req(sl=1.1100), bar(1.1, 1.1, 1.1, 1.1)).reason == "stop_on_wrong_side_of_fill"


# ---- whole-run invariants ------------------------------------------------------------------
def test_synthetic_run_produces_trades():
    assert len(RES.trades) >= 10


def test_balance_reconciles_with_trades_and_equity():
    tr = RES.trades
    assert abs(10_000 + tr["pnl_net"].sum() - RES.equity["balance"].iloc[-1]) < 1e-6
    assert abs(RES.equity["equity"].iloc[-1] - RES.equity["balance"].iloc[-1]) < 1e-6      # flat at end


def test_no_overlapping_positions_and_sane_fields():
    tr = RES.trades.sort_values("entry_time")
    assert (tr["entry_time"].iloc[1:].to_numpy() >= tr["exit_time"].iloc[:-1].to_numpy()).all()
    assert (tr["lots"] >= 0.01).all() and (tr["risk_amount"] > 0).all()
    longs = tr[tr["direction"] == "long"]
    assert (longs["sl"] < longs["entry_price"]).all() and (longs["tp"] > longs["entry_price"]).all()
    shorts = tr[tr["direction"] == "short"]
    assert (shorts["sl"] > shorts["entry_price"]).all() and (shorts["tp"] < shorts["entry_price"]).all()


def test_risk_per_trade_respected_in_run():
    assert (RES.trades["risk_amount"] <= 0.005 * RES.equity["equity"].max() + 1e-6).all()


def test_rejections_are_logged_with_reasons():
    cfg = loose_cfg(costs={"reject_probability": 0.9})
    res = backtest.run_backtest(cfg, DF)
    assert len(res.rejections) > 0 and "broker_random_reject" in set(res.rejections["reason"])
    assert len(res.trades) < len(RES.trades)


def test_decision_log_records_passed_and_failed_conditions():
    d = RES.decisions
    assert len(d) > 0 and {"passed", "failed", "stage"} <= set(d.columns)
    sig = d[d["signal"]]
    assert len(sig) >= len(RES.trades)
    # every REQUIRED layer passed on a signal row (other setup timeframes may legitimately fail)
    for layer in ("session", "bias_agreement", "setup_timeframes", "setup_unused", "trigger"):
        if layer == "session":
            continue                                    # sessions are disabled in the loose test config
        assert sig["passed"].str.contains(layer).all(), layer
        assert not sig["failed"].str.contains(rf"(?:^|\|){layer}(?:$|\|)").any(), layer
    assert d[~d["signal"]]["failed"].ne("").any()


def test_no_lookahead_truncating_future_data_does_not_change_past_trades():
    cut = DF.index[int(len(DF) * 0.6)]
    part = backtest.run_backtest(CFG, DF[DF.index < cut])
    key = ["entry_time", "direction", "entry_price", "exit_time", "exit_price", "lots"]
    full = {tuple(r) for r in RES.trades[key].itertuples(index=False)}
    done = part.trades[part.trades["exit_reason"] != "end_of_data"]
    assert len(done) >= 3
    for r in done[key].itertuples(index=False):
        assert tuple(r) in full
    # signals/decisions before the cut are identical as well
    a = RES.decisions[RES.decisions["time"] < cut - pd.Timedelta(hours=8)][["time", "stage", "signal", "passed", "failed"]]
    b = part.decisions[part.decisions["time"] < cut - pd.Timedelta(hours=8)][["time", "stage", "signal", "passed", "failed"]]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_kill_switch_halts_all_further_trading():
    cfg = loose_cfg(risk={"kill_switch": {"max_consecutive_losses": 2, "max_drawdown": 0.5}})
    res = backtest.run_backtest(cfg, DF)
    assert res.stats["kill_switch"] is not None
    assert len(res.trades) < len(RES.trades)
    n_loss_run = 0
    for p in res.trades["pnl_net"]:
        n_loss_run = n_loss_run + 1 if p < 0 else 0
    assert n_loss_run <= 2


def test_daily_loss_limit_in_run():
    cfg = loose_cfg(risk={"max_daily_loss": 0.001})
    res = backtest.run_backtest(cfg, DF)
    eq = res.equity.set_index("time")["equity"]
    for _, g in eq.groupby(eq.index.date):
        assert g.min() / g.iloc[0] - 1 > -0.02          # limit is tiny; never a blown day
    assert len(res.trades) <= len(RES.trades)


def test_missing_data_does_not_break_backtest_and_drops_thin_bars():
    df = DF.drop(DF.index[1000:1200])
    res = backtest.run_backtest(CFG, df)
    q = res.stats["data_quality"]
    assert q["missing_data"]["gaps_total"] >= 1 and q["bars"]["15min"] < len(DF) // 15
    assert q["missing_data"]["filled_bars"] == 0


def test_run_is_deterministic():
    again = backtest.run_backtest(CFG, DF)
    pd.testing.assert_frame_equal(again.trades, RES.trades)


def test_max_open_positions_one_never_violated_even_with_many_signals():
    assert (RES.trades.sort_values("entry_time")["entry_time"].diff().dropna() > pd.Timedelta(0)).all()


# ---- baselines & reporting ---------------------------------------------------------------------
def test_baselines_computed():
    frames, _ = backtest.prepare_frames(CFG, DF)
    b = backtest.compute_baselines(CFG, frames, RES.trades, seeds=3)
    assert "buy_and_hold" in b and b["random_entry"]["seeds"] == 3
    assert b["random_entry"]["expectancy_r_p5"] <= b["random_entry"]["expectancy_r_p95"]


def fake_trades(pnls, rs=None, **cols):
    n = len(pnls)
    df = pd.DataFrame({"pnl_net": pnls, "r_multiple": rs if rs is not None else [p / 50 for p in pnls],
                       "symbol": "EURUSD", "session": "london", "setup_tf": "5min", "direction": "long",
                       "exit_reason": "take_profit", "commission": 0.0, "spread_cost": 0.0,
                       "slippage_cost": 0.0, "minutes_held": 30.0})
    for k, v in cols.items():
        df[k] = v
    return df


def fake_equity(start, pnls):
    eq = start + np.cumsum([0] + list(pnls))
    return pd.DataFrame({"time": pd.date_range("2024-01-01", periods=len(eq), freq="1D", tz="UTC"),
                         "equity": eq, "balance": eq})


def test_metrics_values():
    pnls = [100, -50, 100, -50, -50, 100]
    m = reporting.compute_metrics(fake_trades(pnls), fake_equity(10_000, pnls), 10_000)
    assert m["n_trades"] == 6 and abs(m["win_rate"] - 0.5) < 1e-12
    assert abs(m["profit_factor"] - 2.0) < 1e-12 and abs(m["payoff_ratio"] - 2.0) < 1e-12
    assert abs(m["expectancy_cash"] - 25.0) < 1e-9 and m["max_consecutive_losses"] == 2
    assert abs(m["max_drawdown_abs"] + 100) < 1e-9 and m["net_pnl"] == 150


def test_drawdown_calculation():
    eq = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=5, freq="1D", tz="UTC"),
                       "equity": [100.0, 120.0, 90.0, 110.0, 130.0], "balance": 0.0})
    m = reporting.compute_metrics(fake_trades([30.0]), eq, 100.0)
    assert abs(m["max_drawdown_pct"] + 25.0) < 1e-9 and abs(m["max_drawdown_duration_days"] - 3.0) < 1e-9


def test_small_sample_warning_and_zero_trade_report():
    pnls = [10, -5, 10]
    rep = reporting.build_report(fake_trades(pnls), fake_equity(1000, pnls), 1000, min_trades=100)
    assert any("SAMPLE TOO SMALL" in w for w in rep["warnings"])
    assert all(r["low_sample"] for r in rep["by_session"])
    empty = reporting.build_report(fake_trades([]).iloc[0:0], fake_equity(1000, []).iloc[0:0], 1000)
    assert any("No trades" in w for w in empty["warnings"])
    assert reporting.render_markdown(empty)


def test_breakdowns_and_bootstrap_ci_warning():
    pnls = [50, -50] * 60
    t = fake_trades(pnls, session=["london", "ny_am"] * 60)
    rep = reporting.build_report(t, fake_equity(10_000, pnls), 10_000, min_trades=100)
    assert {r["group"] for r in rep["by_session"]} == {"london", "ny_am"}
    assert any("includes zero" in w for w in rep["warnings"])
    assert not any("SAMPLE TOO SMALL" in w for w in rep["warnings"])
    assert sum(rep["r_distribution"]["histogram"].values()) == 120


def test_report_files_roundtrip():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        rep = reporting.build_report(RES.trades, RES.equity, 10_000, symbol="EURUSD")
        reporting.write_report(d, rep, trades=RES.trades, equity=RES.equity, decisions=RES.decisions,
                               rejections=RES.rejections, config_snapshot=RES.config_snapshot)
        again = reporting.regenerate_report(d)
        assert again["metrics"]["n_trades"] == rep["metrics"]["n_trades"]
        import os
        assert {"summary.md", "summary.json", "trades.csv", "equity.csv", "decisions.csv",
                "config_snapshot.yaml"} <= set(os.listdir(d))
