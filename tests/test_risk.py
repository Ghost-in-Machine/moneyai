import os
import tempfile

import pytest

from helpers import loose_cfg
from ict_bot.config import Config, ConfigError
from ict_bot.portfolio import InstrumentSpec
from ict_bot.risk import RiskManager, RiskParams

SPEC = InstrumentSpec()                       # EURUSD, 100k contract, 1 pip = 0.0001
DAY = 86_400 * 10**9


def rm(**kw):
    return RiskManager(RiskParams(**kw), SPEC, 10_000.0)


def test_position_size_matches_risk_budget():
    r = rm().size(10_000, 1.1000, 1.0990)     # 10 pips; $10/pip/lot -> $100 per lot; risk $50
    assert r.lots == 0.5 and abs(r.risk_amount - 50.0) < 1e-6


def test_lots_floor_to_step_and_cap_at_max():
    assert rm().size(10_000, 1.1000, 1.0987).lots == 0.38          # 0.3846 -> 0.38
    big = RiskManager(RiskParams(risk_per_trade=0.05), SPEC, 1e7)
    assert big.size(1e7, 1.1, 1.0999).lots == SPEC.max_lot


def test_below_min_lot_is_rejected_not_rounded_up():
    r = rm().size(500, 1.1000, 1.0900)
    assert r.lots == 0 and r.reason == "below_min_lot"


def test_invalid_stop_or_balance():
    assert rm().size(10_000, 1.1, 1.1).reason == "invalid_stop_or_balance"
    assert rm().size(0, 1.1, 1.0).lots == 0


def test_never_size_up_after_loss():
    r = rm()
    first = r.size(10_000, 1.1000, 1.0950)             # 50 pips -> 0.1 lots
    r.on_trade_closed(-50.0, first.lots, 0)
    tighter = r.size(9_950, 1.1000, 1.0990)            # would be ~0.5 lots at fixed-fraction risk
    assert tighter.lots <= first.lots
    r.on_trade_closed(+80.0, tighter.lots, 0)          # after a win the cap is lifted
    assert r.size(10_030, 1.1000, 1.0990).lots > first.lots


def test_risk_per_trade_never_exceeds_configured_fraction():
    r = rm(risk_per_trade=0.01)
    for stop in (1.0995, 1.0990, 1.0950, 1.0800):
        s = r.size(10_000, 1.1, stop)
        assert s.risk_amount <= 100.0 + 1e-6


def test_daily_loss_limit_blocks_and_resets_next_day():
    r = rm(max_daily_loss=0.02)
    r.on_bar_close(1 * DAY, 10_000)
    assert r.can_open(0, 1 * DAY)[0]
    r.on_bar_close(1 * DAY + 60, 9_790)                # -2.1%
    ok, why = r.can_open(0, 1 * DAY + 60)
    assert not ok and why == "daily_loss_limit" and r.should_flatten()
    r.on_bar_close(2 * DAY, 9_790)                     # new day: baseline resets
    assert r.can_open(0, 2 * DAY)[0]


def test_daily_loss_flatten_flag():
    r = rm(max_daily_loss=0.01, flatten_on_daily_limit=False)
    r.on_bar_close(DAY, 10_000)
    r.on_bar_close(DAY + 1, 9_800)
    assert not r.can_open(0, DAY + 1)[0] and not r.should_flatten()


def test_max_open_positions():
    r = rm(max_open_positions=2)
    assert r.can_open(1, 0)[0]
    ok, why = r.can_open(2, 0)
    assert not ok and why == "max_open_positions"


def test_kill_switch_on_drawdown_is_latched():
    r = rm(kill_max_drawdown=0.10)
    r.on_bar_close(0, 10_000)
    r.on_bar_close(1, 8_900)
    assert r.killed and r.should_flatten()
    r.on_bar_close(2, 12_000)                           # recovery does not clear it
    assert r.killed and not r.can_open(0, 2)[0]


def test_kill_switch_on_consecutive_losses():
    r = rm(kill_max_consecutive_losses=3)
    for _ in range(2):
        r.on_trade_closed(-10, 0.1, 0)
    assert not r.killed
    r.on_trade_closed(-10, 0.1, 0)
    assert r.killed and "consecutive" in r.kill_reason
    r2 = rm(kill_max_consecutive_losses=3)
    r2.on_trade_closed(-10, 0.1, 0); r2.on_trade_closed(+5, 0.1, 0); r2.on_trade_closed(-10, 0.1, 0)
    assert not r2.killed


def test_kill_switch_file():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "KILL")
        r = RiskManager(RiskParams(kill_file=path), SPEC, 10_000.0, check_kill_file=True)
        r.on_bar_close(0, 10_000)
        assert not r.killed
        open(path, "w").close()
        r.on_bar_close(1, 10_000)
        assert r.killed
        os.remove(path)
        r.on_bar_close(2, 10_000)
        assert r.killed                                 # still latched
        r.reset_kill_switch()
        assert not r.killed


def test_exit_levels_rr_and_validation():
    r = rm(stop_buffer_pips=1.0, take_profit_rr=2.0, max_stop_pips=30)
    stop, tp, why = r.build_exit_levels("long", 1.1000, 1.0980, 1.0990)
    assert abs(stop - 1.0979) < 1e-9 and abs(tp - (1.1000 + 2 * 0.0021)) < 1e-9 and why == ""
    stop, tp, _ = r.build_exit_levels("short", 1.1000, 1.1020, 1.1010)
    assert abs(stop - 1.1021) < 1e-9 and abs(tp - (1.1000 - 2 * 0.0021)) < 1e-9
    assert r.build_exit_levels("long", 1.1000, 1.1010, 1.1005)[2] == "stop_on_wrong_side"
    assert r.build_exit_levels("long", 1.1000, 1.0999, 1.0999)[2].startswith("stop_too_close")
    assert r.build_exit_levels("long", 1.1000, 1.0900, 1.0900)[2].startswith("stop_too_wide")
    fvg = rm(stop_mode="fvg_far_edge", stop_buffer_pips=0.0)
    assert abs(fvg.build_exit_levels("long", 1.1000, 1.0980, 1.0990)[0] - 1.0990) < 1e-9


# ---- config-level safety ------------------------------------------------------------------
def test_config_rejects_unsafe_risk_settings():
    for bad in ({"risk": {"risk_per_trade": 0.2}}, {"risk": {"risk_per_trade": 0}},
                {"risk": {"max_daily_loss": 0}}, {"risk": {"max_daily_loss": None}},
                {"risk": {"max_open_positions": 0}}, {"risk": {"kill_switch": {"max_drawdown": 0}}},
                {"risk": {"kill_switch": {"max_drawdown": 0.9}}}, {"risk": {"take_profit_rr": 0}},
                {"costs": {"reject_probability": 1.0}}, {"costs": {"intrabar_priority": "tp_first"}}):
        with pytest.raises(ConfigError):
            Config.from_dict(bad)


def test_config_rejects_loss_recovery_sizing_keys():
    for key in ("martingale", "increase_after_loss", "recovery_mode"):
        with pytest.raises(ConfigError, match="recovery"):
            Config.from_dict({"risk": {key: True}})


def test_config_rejects_unknown_keys_and_bad_timeframes():
    with pytest.raises(ConfigError, match="unknown setting"):
        Config.from_dict({"risk": {"risk_per_trad": 0.01}})
    with pytest.raises(ConfigError):
        Config.from_dict({"timeframes": {"bias": ["5min"], "setup": ["15min"], "trigger": "1min"}})
    with pytest.raises(ConfigError):
        Config.from_dict({"timeframes": {"bias": ["4h"], "setup": ["1min"], "trigger": "1min"}})
    with pytest.raises(ConfigError):
        Config.from_dict({"sessions": {"allowed": ["nonexistent"]}})


def test_defaults_are_valid():
    c = Config.from_dict({})
    assert c.risk.risk_per_trade <= 0.01 and c.execution.mode == "paper"
