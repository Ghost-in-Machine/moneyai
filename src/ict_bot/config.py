"""Load and validate YAML configuration; reject unsafe settings.

Design rules enforced here:
* Unknown keys are errors (typos must not silently fall back to defaults).
* Credentials are never allowed in YAML; only *names* of environment variables.
* Risk limits cannot be disabled; loss-recovery sizing keys are rejected.
* Live order placement needs several independent opt-ins (see
  ``ensure_live_execution_permitted``).
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml


class ConfigError(ValueError):
    """Raised when a configuration is invalid or unsafe."""


DEFAULTS: dict[str, Any] = {
    "run": {"name": "ict2022", "mode": "backtest", "seed": 42,
            "output_dir": "reports", "log_dir": "logs", "log_level": "INFO"},
    "data": {
        "source": "csv", "csv_path": "data/raw/EURUSD_M1.csv",
        "timestamp_column": "timestamp", "timezone": "UTC",
        "start": None, "end": None,
        "base_timeframe": "1min",
        "htf_offset": "0min",            # bucket anchor for resampling (see README)
        "min_bar_coverage": 0.8,         # drop resampled bars built from < this share of 1m bars
        "missing_data_policy": "drop",   # drop | ffill | fail
        "max_ffill_bars": 3,
        "market_closed_gap_minutes": 120,
        "invalid_row_policy": "fail",    # fail | drop
        "duplicate_policy": "keep_last", # keep_last | fail
        "use_data_spread": False,        # use per-bar 'spread' column (price units) if present
        "mt5": {"server_utc_offset_hours": 0, "history_bars": 20000, "poll_seconds": 5},
    },
    "instrument": {"symbol": "EURUSD", "pip_size": 0.0001, "contract_size": 100000,
                   "quote_to_account": 1.0, "min_lot": 0.01, "lot_step": 0.01,
                   "max_lot": 5.0, "min_stop_pips": 3.0, "leverage": 30},
    "account": {"initial_balance": 10000.0, "currency": "USD"},
    "timeframes": {"bias": ["4h", "1h"], "setup": ["15min", "5min"], "trigger": "1min"},
    "bias": {"swing_left": 2, "swing_right": 2, "window_bars": 150,
             "agreement": "all",              # all | any
             "use_premium_discount": False, "equilibrium_ratio": 0.5},
    "sessions": {"enabled": True, "timezone": "America/New_York",
                 "windows": {"london": ["02:00", "05:00"], "ny_am": ["07:00", "10:00"],
                             "ny_pm": ["13:30", "16:00"], "asia": ["20:00", "00:00"]},
                 "allowed": ["london", "ny_am"], "trade_weekdays": [0, 1, 2, 3, 4]},
    "setup": {
        "swing_left": 2, "swing_right": 2, "window_bars": 300,
        "require_all_timeframes": False, "max_age_bars": 24, "max_sweep_candidates": 5,
        "sweep": {"enabled": True, "min_sweep_pips": 1.0, "require_close_back_inside": True,
                  "lookback_swings": 5, "max_age_bars": 20},
        "mss": {"enabled": True, "close_beyond": True, "min_body_ratio": 0.5,
                "max_bars_after_sweep": 10},
        "fvg": {"min_gap_pips": 1.0, "max_bars_after_mss": 3, "mitigation": "full"},
        "dealing_range": {"enabled": True, "max_discount_ratio": 0.5},
    },
    "trigger": {"mode": "reject_close",      # reject_close | micro_mss
                "close_beyond_fvg_mid": True, "swing_left": 1, "swing_right": 1,
                "min_body_ratio": 0.4, "window_bars": 90,
                "invalidate_on_close_through_fvg": True},
    "risk": {"risk_per_trade": 0.005, "max_daily_loss": 0.02, "max_open_positions": 1,
             "stop_mode": "leg_extreme",      # leg_extreme | fvg_far_edge
             "stop_buffer_pips": 0.5, "max_stop_pips": 30.0,
             "take_profit_rr": 2.0, "max_hold_minutes": 480,
             "day_timezone": "UTC", "flatten_on_daily_limit": True,
             "kill_switch": {"file": "KILL_SWITCH", "max_drawdown": 0.10,
                             "max_consecutive_losses": 6}},
    "costs": {"spread_pips": 1.0, "slippage_pips": 0.5, "commission_per_lot_per_side": 3.5,
              "reject_probability": 0.01, "max_spread_pips": 3.0,
              "intrabar_priority": "stop_first"},
    "execution": {"mode": "paper", "enable_live_orders": False,
                  "mt5": {"credentials_env": {"login": "ICT_MT5_LOGIN",
                                              "password": "ICT_MT5_PASSWORD",
                                              "server": "ICT_MT5_SERVER"},
                          "allow_real_account": False, "magic_number": 220222,
                          "deviation_points": 10, "symbol_suffix": ""}},
    "report": {"min_trades": 100, "min_group_trades": 30, "baseline_seeds": 10,
               "bootstrap_samples": 2000},
}

FREE_FORM_PATHS = {"sessions.windows"}
FORBIDDEN_SIZING_KEYS = {"martingale", "increase_after_loss", "double_down", "recovery_mode",
                         "size_multiplier_after_loss", "scale_up_after_loss", "revenge_trading"}
SECRET_SUBSTRINGS = ("password", "passwd", "secret", "token", "api_key", "apikey", "private_key")
SECRET_EXACT = {"login", "server", "account_number"}
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
CRED_PATH = "execution.mt5.credentials_env"


class Section:
    """Read-only attribute / mapping view over a nested dict."""

    def __init__(self, data: Mapping[str, Any]):
        object.__setattr__(self, "_d", data)

    def __getattr__(self, name: str):
        try:
            v = self._d[name]
        except KeyError as e:
            raise AttributeError(name) from e
        return Section(v) if isinstance(v, dict) else v

    def __getitem__(self, k):
        v = self._d[k]
        return Section(v) if isinstance(v, dict) else v

    def __contains__(self, k):
        return k in self._d

    def items(self):
        return self._d.items()

    def get(self, k, default=None):
        return self._d.get(k, default)

    def to_dict(self) -> dict:
        return copy.deepcopy(self._d)

    def __setattr__(self, k, v):
        raise AttributeError("configuration is read-only")


class Config:
    def __init__(self, raw: dict[str, Any], warnings: list[str] | None = None):
        self.raw = raw
        self.warnings = warnings or []

    def __getattr__(self, name: str):
        if name in ("raw", "warnings"):
            raise AttributeError(name)
        try:
            v = self.raw[name]
        except KeyError as e:
            raise AttributeError(name) from e
        return Section(v) if isinstance(v, dict) else v

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self.raw)

    @classmethod
    def from_dict(cls, user: Mapping[str, Any] | None) -> "Config":
        errors: list[str] = []
        warnings: list[str] = []
        user = dict(user or {})
        _scan_forbidden(user, "", errors)
        merged = _merge(DEFAULTS, user, "", errors)
        if not errors:
            _validate(merged, errors, warnings)
        if errors:
            raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))
        return cls(merged, warnings)


def load_config(path: str | os.PathLike) -> Config:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError("top level of the config must be a mapping")
    return Config.from_dict(data)


def _scan_forbidden(d: Any, path: str, errors: list[str]) -> None:
    if not isinstance(d, dict):
        return
    for k, v in d.items():
        p = f"{path}.{k}" if path else str(k)
        kl = str(k).lower()
        if kl in FORBIDDEN_SIZING_KEYS:
            errors.append(f"{p}: loss-recovery position sizing is not allowed")
        in_cred = path == CRED_PATH
        if not in_cred and (kl in SECRET_EXACT or any(s in kl for s in SECRET_SUBSTRINGS)):
            errors.append(f"{p}: credentials must never be in the config; "
                          f"supply them via environment variables named in {CRED_PATH}")
        if in_cred and not (isinstance(v, str) and ENV_NAME.match(v)):
            errors.append(f"{p}: must be the NAME of an environment variable (e.g. ICT_MT5_LOGIN), "
                          "not a credential value")
        _scan_forbidden(v, p, errors)


def _merge(defaults: dict, user: dict, path: str, errors: list[str]) -> dict:
    out = copy.deepcopy(defaults)
    for k, v in user.items():
        p = f"{path}.{k}" if path else str(k)
        if k not in defaults:
            errors.append(f"unknown setting: {p}")
            continue
        if isinstance(defaults[k], dict) and p not in FREE_FORM_PATHS:
            if not isinstance(v, dict):
                errors.append(f"{p}: expected a mapping")
                continue
            out[k] = _merge(defaults[k], v, p, errors)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _td(x: Any) -> pd.Timedelta | None:
    try:
        d = pd.Timedelta(x)
        return d if d > pd.Timedelta(0) else None
    except Exception:
        return None


def _hhmm(s: Any) -> int | None:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", str(s))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if mi > 59 or h > 24 or (h == 24 and mi):
        return None
    return h * 60 + mi


def _validate(c: dict, errors: list[str], warnings: list[str]) -> None:
    e = errors.append

    def num(path: str, v: Any, lo: float | None = None, hi: float | None = None,
            lo_incl: bool = False, hi_incl: bool = True) -> None:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            e(f"{path}: must be a number"); return
        if lo is not None and (v < lo if lo_incl else v <= lo):
            e(f"{path}: must be {'>=' if lo_incl else '>'} {lo}")
        if hi is not None and (v > hi if hi_incl else v >= hi):
            e(f"{path}: must be {'<=' if hi_incl else '<'} {hi}")

    def choice(path: str, v: Any, opts: tuple) -> None:
        if v not in opts:
            e(f"{path}: must be one of {opts}")

    choice("run.mode", c["run"]["mode"], ("backtest", "paper"))
    d = c["data"]
    choice("data.source", d["source"], ("csv", "mt5"))
    choice("data.missing_data_policy", d["missing_data_policy"], ("drop", "ffill", "fail"))
    choice("data.invalid_row_policy", d["invalid_row_policy"], ("fail", "drop"))
    choice("data.duplicate_policy", d["duplicate_policy"], ("keep_last", "fail"))
    num("data.min_bar_coverage", d["min_bar_coverage"], 0, 1)
    num("data.max_ffill_bars", d["max_ffill_bars"], 0, 60, lo_incl=True)
    if _td(d["htf_offset"] if d["htf_offset"] != "0min" else "1min") is None:
        e("data.htf_offset: invalid duration")

    # timeframes
    tf = c["timeframes"]
    base = _td(d["base_timeframe"])
    if base is None:
        e("data.base_timeframe: invalid")
    if tf["trigger"] != d["base_timeframe"]:
        e("timeframes.trigger must equal data.base_timeframe (the 1-minute entry trigger)")
    for name in ("bias", "setup"):
        if not isinstance(tf[name], list) or not tf[name]:
            e(f"timeframes.{name}: must be a non-empty list")
    if not any("timeframes" in x for x in errors) and base is not None:
        deltas = {}
        for name in ("bias", "setup"):
            ds = [_td(x) for x in tf[name]]
            if any(x is None for x in ds):
                e(f"timeframes.{name}: invalid timeframe"); continue
            deltas[name] = ds
            for x in ds:
                if x % base != pd.Timedelta(0):
                    e(f"timeframes.{name}: {x} is not a multiple of the base timeframe")
        if len(deltas) == 2:
            if min(deltas["bias"]) <= max(deltas["setup"]):
                e("timeframes: every bias timeframe must be longer than every setup timeframe")
            if min(deltas["setup"]) <= base:
                e("timeframes: setup timeframes must be longer than the trigger timeframe")

    ins = c["instrument"]
    for k in ("pip_size", "contract_size", "quote_to_account", "min_lot", "lot_step", "max_lot", "leverage"):
        num(f"instrument.{k}", ins[k], 0)
    num("instrument.min_stop_pips", ins["min_stop_pips"], 0, lo_incl=True)
    if isinstance(ins["max_lot"], (int, float)) and isinstance(ins["min_lot"], (int, float)) \
            and ins["max_lot"] < ins["min_lot"]:
        e("instrument.max_lot must be >= min_lot")
    num("account.initial_balance", c["account"]["initial_balance"], 0)

    b = c["bias"]
    choice("bias.agreement", b["agreement"], ("all", "any"))
    for k in ("swing_left", "swing_right", "window_bars"):
        num(f"bias.{k}", b[k], 1, lo_incl=True)
    num("bias.equilibrium_ratio", b["equilibrium_ratio"], 0, 1)

    s = c["sessions"]
    tzname = s["timezone"]
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(tzname)
    except Exception:
        e(f"sessions.timezone: unknown time zone {tzname!r}")
    for name, w in s["windows"].items():
        if not (isinstance(w, (list, tuple)) and len(w) == 2 and _hhmm(w[0]) is not None
                and _hhmm(w[1]) is not None):
            e(f"sessions.windows.{name}: expected [\"HH:MM\", \"HH:MM\"]")
    if s["enabled"]:
        unknown = [a for a in s["allowed"] if a not in s["windows"]]
        if unknown or not s["allowed"]:
            e(f"sessions.allowed: must be a non-empty subset of windows (unknown: {unknown})")
    else:
        warnings.append("sessions.enabled is false: signals may fire at any time of day")
    if not all(isinstance(x, int) and 0 <= x <= 6 for x in s["trade_weekdays"]):
        e("sessions.trade_weekdays: integers 0 (Mon) .. 6 (Sun)")

    st = c["setup"]
    for k in ("swing_left", "swing_right", "window_bars", "max_age_bars", "max_sweep_candidates"):
        num(f"setup.{k}", st[k], 1, lo_incl=True)
    num("setup.sweep.min_sweep_pips", st["sweep"]["min_sweep_pips"], 0, lo_incl=True)
    num("setup.sweep.lookback_swings", st["sweep"]["lookback_swings"], 1, lo_incl=True)
    num("setup.sweep.max_age_bars", st["sweep"]["max_age_bars"], 1, lo_incl=True)
    num("setup.mss.min_body_ratio", st["mss"]["min_body_ratio"], 0, 1, lo_incl=True)
    num("setup.mss.max_bars_after_sweep", st["mss"]["max_bars_after_sweep"], 1, lo_incl=True)
    num("setup.fvg.min_gap_pips", st["fvg"]["min_gap_pips"], 0, lo_incl=True)
    num("setup.fvg.max_bars_after_mss", st["fvg"]["max_bars_after_mss"], 0, lo_incl=True)
    choice("setup.fvg.mitigation", st["fvg"]["mitigation"], ("full", "touch"))
    num("setup.dealing_range.max_discount_ratio", st["dealing_range"]["max_discount_ratio"], 0, 1)

    t = c["trigger"]
    choice("trigger.mode", t["mode"], ("reject_close", "micro_mss"))
    for k in ("swing_left", "swing_right", "window_bars"):
        num(f"trigger.{k}", t[k], 1, lo_incl=True)
    num("trigger.min_body_ratio", t["min_body_ratio"], 0, 1, lo_incl=True)

    r = c["risk"]
    num("risk.risk_per_trade", r["risk_per_trade"], 0, 0.05)
    if isinstance(r["risk_per_trade"], (int, float)) and r["risk_per_trade"] > 0.02:
        warnings.append("risk.risk_per_trade above 2% is aggressive")
    num("risk.max_daily_loss", r["max_daily_loss"], 0, 0.2)
    num("risk.max_open_positions", r["max_open_positions"], 1, 10, lo_incl=True)
    choice("risk.stop_mode", r["stop_mode"], ("leg_extreme", "fvg_far_edge"))
    num("risk.stop_buffer_pips", r["stop_buffer_pips"], 0, lo_incl=True)
    num("risk.max_stop_pips", r["max_stop_pips"], 0)
    num("risk.take_profit_rr", r["take_profit_rr"], 0)
    if r["max_hold_minutes"] is not None:
        num("risk.max_hold_minutes", r["max_hold_minutes"], 0)
    ks = r["kill_switch"]
    num("risk.kill_switch.max_drawdown", ks["max_drawdown"], 0, 0.5)
    num("risk.kill_switch.max_consecutive_losses", ks["max_consecutive_losses"], 1, lo_incl=True)
    if not ks["file"]:
        e("risk.kill_switch.file: required (path of the manual kill-switch file)")
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(r["day_timezone"])
    except Exception:
        e("risk.day_timezone: unknown time zone")

    k = c["costs"]
    for key in ("spread_pips", "slippage_pips", "commission_per_lot_per_side", "max_spread_pips"):
        num(f"costs.{key}", k[key], 0, lo_incl=True)
    num("costs.reject_probability", k["reject_probability"], 0, 1, lo_incl=True, hi_incl=False)
    if k["intrabar_priority"] != "stop_first":
        e("costs.intrabar_priority: only 'stop_first' is allowed (optimistic take-profit-first "
          "ordering inflates backtests)")

    x = c["execution"]
    choice("execution.mode", x["mode"], ("paper", "mt5"))
    if x["mode"] == "mt5" and not x["enable_live_orders"]:
        e("execution.mode 'mt5' requires execution.enable_live_orders: true (explicit opt-in)")
    if x["mode"] == "paper" and x["enable_live_orders"]:
        e("execution.enable_live_orders is true but execution.mode is 'paper': refusing ambiguous config")
    if x["enable_live_orders"]:
        warnings.append("LIVE ORDER PLACEMENT IS ENABLED IN CONFIG; still needs CLI flag and env opt-in")

    rp = c["report"]
    num("report.min_trades", rp["min_trades"], 1, lo_incl=True)
    num("report.baseline_seeds", rp["baseline_seeds"], 0, 100, lo_incl=True)


def ensure_live_execution_permitted(cfg: Config, *, cli_confirmed: bool,
                                    env: Mapping[str, str] | None = None) -> None:
    """Raise ConfigError unless EVERY independent opt-in for live order placement is present.

    Required: execution.mode == 'mt5', enable_live_orders: true, the CLI flag
    --enable-execution, env ICT_BOT_ENABLE_EXECUTION=YES, and the three credential
    environment variables set. Only variable *names* are ever reported.
    """
    env = os.environ if env is None else env
    problems = []
    if cfg.execution.mode != "mt5":
        problems.append("execution.mode is not 'mt5'")
    if not cfg.execution.enable_live_orders:
        problems.append("execution.enable_live_orders is not true")
    if not cli_confirmed:
        problems.append("CLI flag --enable-execution not given")
    if env.get("ICT_BOT_ENABLE_EXECUTION") != "YES":
        problems.append("environment variable ICT_BOT_ENABLE_EXECUTION must equal YES")
    for role, name in cfg.execution.mt5.credentials_env.items():
        if not env.get(name):
            problems.append(f"environment variable {name} ({role}) is not set")
    if problems:
        raise ConfigError("live execution is not permitted:\n  - " + "\n  - ".join(problems))
