import json
import os
import tempfile

import pytest
import yaml

from ict_bot import backtest, cli
from ict_bot.config import Config, ConfigError, ensure_live_execution_permitted, load_config
from ict_bot.execution.base import BrokerAdapter
from ict_bot.execution.mt5 import MT5Broker
from ict_bot.execution.paper import PaperBroker
from ict_bot.logging_setup import REDACTED, JsonRedactingFormatter, redact, register_secret, setup_logging
from helpers import frame_df

LIVE = {"execution": {"mode": "mt5", "enable_live_orders": True}}
ENV = {"ICT_BOT_ENABLE_EXECUTION": "YES", "ICT_MT5_LOGIN": "12345678", "ICT_MT5_PASSWORD": "s3cretpw",
       "ICT_MT5_SERVER": "Broker-Demo"}


def test_default_configuration_is_non_executing():
    c = Config.from_dict({})
    assert c.execution.mode == "paper" and c.execution.enable_live_orders is False
    assert c.execution.mt5.allow_real_account is False and c.run.mode == "backtest"
    for p in ("config/backtest.yaml", "config/paper_mt5.yaml"):
        cfg = load_config(os.path.join(os.path.dirname(__file__), "..", p))
        assert cfg.execution.mode == "paper" and not cfg.execution.enable_live_orders


def test_paper_broker_never_executes_real_orders():
    assert PaperBroker.executes_real_orders is False and issubclass(PaperBroker, BrokerAdapter)


def test_config_rejects_credentials_in_yaml():
    for bad in ({"execution": {"mt5": {"password": "hunter2"}}}, {"data": {"api_key": "x"}},
                {"execution": {"mt5": {"login": 123}}}, {"run": {"token": "abc"}},
                {"execution": {"mt5": {"credentials_env": {"password": "hunter2"}}}}):
        with pytest.raises(ConfigError, match="credential|ENV|environment|NAME"):
            Config.from_dict(bad)


def test_config_requires_explicit_enable_for_mt5_and_rejects_ambiguity():
    with pytest.raises(ConfigError, match="enable_live_orders"):
        Config.from_dict({"execution": {"mode": "mt5"}})
    with pytest.raises(ConfigError, match="ambiguous"):
        Config.from_dict({"execution": {"mode": "paper", "enable_live_orders": True}})
    assert Config.from_dict(LIVE).warnings


def test_live_execution_needs_every_opt_in():
    cfg = Config.from_dict(LIVE)
    ensure_live_execution_permitted(cfg, cli_confirmed=True, env=ENV)               # all present: ok
    with pytest.raises(ConfigError, match="--enable-execution"):
        ensure_live_execution_permitted(cfg, cli_confirmed=False, env=ENV)
    with pytest.raises(ConfigError, match="ICT_BOT_ENABLE_EXECUTION"):
        ensure_live_execution_permitted(cfg, cli_confirmed=True, env={k: v for k, v in ENV.items() if k != "ICT_BOT_ENABLE_EXECUTION"})
    with pytest.raises(ConfigError, match="ICT_MT5_PASSWORD"):
        ensure_live_execution_permitted(cfg, cli_confirmed=True, env={k: v for k, v in ENV.items() if k != "ICT_MT5_PASSWORD"})
    with pytest.raises(ConfigError, match="execution.mode"):
        ensure_live_execution_permitted(Config.from_dict({}), cli_confirmed=True, env=ENV)


def test_error_messages_do_not_leak_secret_values():
    cfg = Config.from_dict(LIVE)
    env = dict(ENV, ICT_BOT_ENABLE_EXECUTION="NO")
    try:
        ensure_live_execution_permitted(cfg, cli_confirmed=True, env=env)
    except ConfigError as e:
        assert "s3cretpw" not in str(e) and "12345678" not in str(e)


def test_mt5_adapter_cannot_be_constructed_without_opt_ins():
    with pytest.raises(ConfigError):
        MT5Broker(Config.from_dict({}), cli_confirmed=True, env=ENV)               # paper config
    with pytest.raises(ConfigError):
        MT5Broker(Config.from_dict(LIVE), cli_confirmed=False, env=ENV)
    with pytest.raises(ConfigError):
        MT5Broker(Config.from_dict(LIVE), cli_confirmed=True, env={})
    b = MT5Broker(Config.from_dict(LIVE), cli_confirmed=True, env=ENV)               # constructing is not connecting
    assert b.executes_real_orders and b._mt5 is None


def test_run_paper_refuses_live_mode_without_cli_flag():
    cfg = Config.from_dict(LIVE)
    with pytest.raises(ConfigError):
        backtest.run_paper(cfg, cli_confirmed=False, df_replay=frame_df())


def test_backtest_command_refuses_execution_config():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "live.yaml")
        with open(path, "w") as fh:
            yaml.safe_dump(LIVE, fh)
        assert cli.main(["backtest", "--config", path, "--demo", "--demo-days", "2"]) == 2


def test_cli_paper_replay_runs_with_simulated_broker():
    cfg = Config.from_dict({"sessions": {"enabled": False}})
    res = backtest.run_paper(cfg, df_replay=frame_df(2), max_bars=1500)
    assert res.stats["mode"] == "paper-replay" and res.stats["bars_1m"] == 1500


def test_logs_redact_secrets():
    with tempfile.TemporaryDirectory() as d:
        log = setup_logging(d, "DEBUG", console=False, name="ict_bot_test")
        register_secret("s3cretpw")
        log.info("connecting with password=hunter2 and value s3cretpw", extra={"ctx": {"password": "x", "n": 1, "nested": {"api_key": "k", "note": "s3cretpw!"}}})
        for h in log.handlers:
            h.flush()
        text = open(os.path.join(d, "ict_bot_test.log")).read()
        for leaked in ("s3cretpw", "hunter2", '"x"', '"k"'):
            assert leaked not in text
        assert REDACTED in text
        rec = json.loads(text.splitlines()[-1])
        assert rec["ctx"]["n"] == 1
        for h in list(log.handlers):
            log.removeHandler(h); h.close()


def test_redact_helper_nested_structures():
    out = redact({"a": [{"secret": "z"}, "login=abc"], "b": "ok"})
    assert out["a"][0]["secret"] == REDACTED and "abc" not in out["a"][1] and out["b"] == "ok"
