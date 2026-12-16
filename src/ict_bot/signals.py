"""ICT-2022 concept detectors and the confluence engine.

Every detector is a pure function over numpy OHLC arrays whose LAST element is the most
recently CLOSED candle; nothing beyond the arrays is ever read (no look-ahead). Long logic is
implemented once; shorts are produced by price-mirroring the arrays (see README for the exact
rule text). All pip thresholds are converted with ``pip_size``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .candles import Frame
from .indicators import (Swings, body_ratio, confirmed_swings, mirror_ohlc,
                         premium_discount_ratio)


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Check:
    name: str
    passed: Optional[bool]          # None = skipped / disabled / not reached
    detail: str = ""


@dataclass(frozen=True)
class Signal:
    time_ns: int
    direction: str                  # "long" | "short"
    setup_tf: str
    setup_key: str
    ref_price: float                # close of the 1m trigger candle (entry fills at NEXT open)
    leg_extreme: float              # sweep/leg extreme: invalidation reference
    fvg_far_edge: float
    fvg_top: float
    fvg_bottom: float
    range_low: float
    range_high: float
    session: str
    stop_price: Optional[float] = None
    checks: tuple = ()


@dataclass
class Decision:
    time_ns: int
    stage: str                      # session | bias | setup | used | trigger | signal
    signal: Optional[Signal]
    checks: list
    fresh: bool = False             # True when new higher-timeframe information was evaluated
    setup_key: str = ""

    def summary(self) -> str:
        parts = []
        for c in self.checks:
            tag = "skip" if c.passed is None else ("PASS" if c.passed else "FAIL")
            parts.append(f"{c.name}={tag}")
        return " ".join(parts)


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class SetupParams:
    swing_left: int = 2
    swing_right: int = 2
    pip_size: float = 0.0001
    sweep_enabled: bool = True
    min_sweep_pips: float = 1.0
    sweep_close_back_inside: bool = True
    sweep_lookback_swings: int = 5
    sweep_max_age_bars: int = 20
    mss_enabled: bool = True
    mss_close_beyond: bool = True
    mss_min_body_ratio: float = 0.5
    mss_max_bars_after_sweep: int = 10
    fvg_min_gap_pips: float = 1.0
    fvg_max_bars_after_mss: int = 3
    fvg_mitigation: str = "full"
    dr_enabled: bool = True
    dr_max_discount_ratio: float = 0.5
    max_setup_age_bars: int = 24
    max_sweep_candidates: int = 5

    @classmethod
    def from_config(cls, cfg) -> "SetupParams":
        s = cfg.setup
        return cls(s.swing_left, s.swing_right, cfg.instrument.pip_size, s.sweep.enabled,
                   s.sweep.min_sweep_pips, s.sweep.require_close_back_inside,
                   s.sweep.lookback_swings, s.sweep.max_age_bars, s.mss.enabled,
                   s.mss.close_beyond, s.mss.min_body_ratio, s.mss.max_bars_after_sweep,
                   s.fvg.min_gap_pips, s.fvg.max_bars_after_mss, s.fvg.mitigation,
                   s.dealing_range.enabled, s.dealing_range.max_discount_ratio,
                   s.max_age_bars, s.max_sweep_candidates)


@dataclass(frozen=True)
class BiasParams:
    swing_left: int = 2
    swing_right: int = 2
    agreement: str = "all"
    use_premium_discount: bool = False
    equilibrium_ratio: float = 0.5

    @classmethod
    def from_config(cls, cfg) -> "BiasParams":
        b = cfg.bias
        return cls(b.swing_left, b.swing_right, b.agreement, b.use_premium_discount, b.equilibrium_ratio)


@dataclass(frozen=True)
class TriggerParams:
    mode: str = "reject_close"
    close_beyond_fvg_mid: bool = True
    swing_left: int = 1
    swing_right: int = 1
    min_body_ratio: float = 0.4
    invalidate_on_close_through_fvg: bool = True

    @classmethod
    def from_config(cls, cfg) -> "TriggerParams":
        t = cfg.trigger
        return cls(t.mode, t.close_beyond_fvg_mid, t.swing_left, t.swing_right,
                   t.min_body_ratio, t.invalidate_on_close_through_fvg)


@dataclass(frozen=True)
class SessionParams:
    enabled: bool = True
    tz: str = "America/New_York"
    windows: dict = field(default_factory=dict)     # name -> (start_min, end_min)
    allowed: tuple = ()
    weekdays: tuple = (0, 1, 2, 3, 4)

    @classmethod
    def from_config(cls, cfg) -> "SessionParams":
        s = cfg.sessions
        wins = {}
        for name, (a, b) in s.windows.items():
            wins[name] = (_hhmm(a), _hhmm(b, end=True))
        return cls(s.enabled, s.timezone, wins, tuple(s.allowed), tuple(s.trade_weekdays))


def _hhmm(s: str, end: bool = False) -> int:
    h, m = (int(x) for x in str(s).split(":"))
    v = h * 60 + m
    return 1440 if (end and v == 0) else v


# --------------------------------------------------------------------------- sessions
def _in_window(minute: int, start: int, end: int) -> bool:
    return start <= minute < end if start < end else (minute >= start or minute < end)


def session_name(ts_ns: int, p: SessionParams) -> str:
    """Name of the first configured window containing the instant (in ``p.tz`` local time),
    or 'off_session'. The instant tested for a signal is the signal time = the CLOSE of the
    1-minute trigger candle = the open of the candle the order will fill on."""
    local = datetime.fromtimestamp(ts_ns / 1e9, tz=ZoneInfo(p.tz))
    minute = local.hour * 60 + local.minute
    for name, (s, e) in p.windows.items():
        if _in_window(minute, s, e):
            return name
    return "off_session"


def session_allowed(ts_ns: int, p: SessionParams) -> tuple[bool, str]:
    if not p.enabled:
        return True, "disabled"
    local = datetime.fromtimestamp(ts_ns / 1e9, tz=ZoneInfo(p.tz))
    name = session_name(ts_ns, p)
    if local.weekday() not in p.weekdays:
        return False, f"{name}/weekday {local.weekday()} not traded"
    return name in p.allowed, name


def check_session(ts_ns: int, p: SessionParams) -> Check:
    if not p.enabled:
        return Check("session", None, "disabled")
    ok, name = session_allowed(ts_ns, p)
    return Check("session", ok, name)


# --------------------------------------------------------------------------- bias
@dataclass(frozen=True)
class BiasResult:
    direction: Optional[str]        # "long" | "short" | None
    checks: list


def structure_trend(h, l, left: int, right: int) -> tuple[str, str]:
    """bullish = last confirmed swing high > previous one AND last swing low > previous one
    (HH + HL); bearish = LH + LL; otherwise neutral."""
    sw = confirmed_swings(h, l, left, right)
    if len(sw.high_idx) < 2 or len(sw.low_idx) < 2:
        return "neutral", "fewer than 2 confirmed swing highs/lows"
    hh, lh = sw.high_price[-1] > sw.high_price[-2], sw.high_price[-1] < sw.high_price[-2]
    hl, ll = sw.low_price[-1] > sw.low_price[-2], sw.low_price[-1] < sw.low_price[-2]
    if hh and hl:
        return "bullish", f"HH {sw.high_price[-1]:.5f} & HL {sw.low_price[-1]:.5f}"
    if lh and ll:
        return "bearish", f"LH {sw.high_price[-1]:.5f} & LL {sw.low_price[-1]:.5f}"
    return "neutral", "mixed swing structure"


def evaluate_bias(arrays: dict, p: BiasParams) -> BiasResult:
    """``arrays``: tf -> (high, low, close) of visible candles. 'all' needs every timeframe
    to show the same non-neutral trend; 'any' needs >=1 non-neutral trend and no conflict."""
    checks, trends = [], {}
    for tf, (h, l, c) in arrays.items():
        trend, detail = structure_trend(h, l, p.swing_left, p.swing_right)
        ok = trend != "neutral"
        if ok and p.use_premium_discount and len(c):
            sw = confirmed_swings(h, l, p.swing_left, p.swing_right)
            ratio = premium_discount_ratio(c[-1], sw.low_price[-1], sw.high_price[-1])
            if trend == "bullish" and not ratio <= p.equilibrium_ratio:
                ok, detail = False, f"{detail}; price in premium (ratio {ratio:.2f})"
            if trend == "bearish" and not ratio >= 1 - p.equilibrium_ratio:
                ok, detail = False, f"{detail}; price in discount (ratio {ratio:.2f})"
        trends[tf] = trend if ok else "neutral"
        checks.append(Check(f"bias[{tf}]", ok, f"{trend}: {detail}"))
    vals = set(trends.values())
    non_neutral = vals - {"neutral"}
    direction = None
    if p.agreement == "all":
        if len(vals) == 1 and non_neutral:
            direction = "long" if "bullish" in non_neutral else "short"
    elif len(non_neutral) == 1:
        direction = "long" if "bullish" in non_neutral else "short"
    checks.append(Check("bias_agreement", direction is not None,
                        f"{p.agreement}: {trends} -> {direction}"))
    return BiasResult(direction, checks)


# --------------------------------------------------------------------------- setup pieces
@dataclass(frozen=True)
class Sweep:
    bar_idx: int
    pivot_idx: int
    level: float
    extreme: float


@dataclass(frozen=True)
class MSS:
    bar_idx: int
    level: float
    pivot_idx: int


@dataclass(frozen=True)
class FVG:
    bar_idx: int                    # third candle (the candle whose close completes the gap)
    top: float
    bottom: float


def iter_sweeps(h, l, c, p: SetupParams, swings: Optional[Swings] = None):
    """Yield sell-side liquidity sweeps (long setups), most recent first.

    A sweep at bar j: some confirmed swing low L (pivot before j, confirmed before j, among the
    last ``sweep_lookback_swings``, not already traded through since its pivot) such that
    ``low[j] <= L - min_sweep`` and, if required, ``close[j] > L`` (closed back inside)."""
    n = len(l)
    sw = swings or confirmed_swings(h, l, p.swing_left, p.swing_right)
    min_sweep = p.min_sweep_pips * p.pip_size
    for j in range(n - 1, max(0, n - p.sweep_max_age_bars) - 1, -1):
        cand = np.nonzero(sw.low_idx + sw.right < j)[0][-p.sweep_lookback_swings:]
        for ci in cand[::-1]:
            pi, level = int(sw.low_idx[ci]), float(sw.low_price[ci])
            if l[j] > level - min_sweep:
                continue
            if p.sweep_close_back_inside and not c[j] > level:
                continue
            if pi + 1 < j and l[pi + 1:j].min() < level:
                continue                      # liquidity already taken earlier
            yield Sweep(j, pi, level, float(l[j]))
            break


def find_sweep(h, l, c, p: SetupParams) -> Optional[Sweep]:
    return next(iter_sweeps(h, l, c, p), None)


def find_mss(o, h, l, c, anchor_idx: int, *, left: int, right: int, close_beyond: bool = True,
             min_body_ratio: float = 0.0, max_bars_after: int = 10,
             swings: Optional[Swings] = None) -> Optional[MSS]:
    """Market structure shift (bullish) after ``anchor_idx``.

    Level = the most recent confirmed swing high whose pivot is before the anchor and which was
    already confirmed before the breaking bar. MSS = the FIRST bar k after the anchor that
    closes above the level (or trades above, if ``close_beyond`` is False) without the level
    having been broken earlier; that bar must be a displacement candle
    (body/range >= ``min_body_ratio``), otherwise there is no MSS."""
    n = len(c)
    sw = swings or confirmed_swings(h, l, left, right)
    series = c if close_beyond else h
    for k in range(anchor_idx + 1, min(n, anchor_idx + 1 + max_bars_after)):
        ok = np.nonzero((sw.high_idx < anchor_idx) & (sw.high_idx + sw.right <= k - 1))[0]
        if len(ok) == 0:
            continue
        pi, level = int(sw.high_idx[ok[-1]]), float(sw.high_price[ok[-1]])
        if pi + 1 <= k - 1 and series[pi + 1:k].max() > level:
            return None                      # level was broken before k without a valid MSS
        if series[k] > level:
            if body_ratio(o[k], h[k], l[k], c[k]) >= min_body_ratio:
                return MSS(k, level, pi)
            return None
    return None


def find_fvg(h, l, sweep_idx: int, mss_idx: int, p: SetupParams) -> Optional[FVG]:
    """Most recent unmitigated bullish fair value gap.

    Bullish FVG at third candle i: ``low[i] > high[i-2]`` with gap >= ``fvg_min_gap_pips``;
    zone = [high[i-2], low[i]]. The middle candle (i-1) must not precede the sweep and
    i <= mss_idx + ``fvg_max_bars_after_mss``. Mitigation: 'full' = a later candle trades down
    to the zone bottom; 'touch' = a later candle trades into the zone at all."""
    n = len(l)
    min_gap = p.fvg_min_gap_pips * p.pip_size
    last_i = min(n - 1, mss_idx + p.fvg_max_bars_after_mss)
    for i in range(last_i, max(sweep_idx + 1, 2) - 1, -1):
        if l[i] - h[i - 2] < min_gap or l[i] <= h[i - 2]:
            continue
        bottom, top = float(h[i - 2]), float(l[i])
        later = l[i + 1:n]
        mitigated = len(later) > 0 and (later.min() <= bottom if p.fvg_mitigation == "full"
                                        else later.min() <= top)
        if not mitigated:
            return FVG(i, top, bottom)
    return None


@dataclass(frozen=True)
class Setup:
    direction: str
    sweep_bar: int
    sweep_level: float
    leg_extreme: float
    mss_bar: int
    mss_level: float
    fvg_bar: int
    fvg_top: float
    fvg_bottom: float
    range_low: float
    range_high: float
    range_ratio: float
    anchor_bar: int


@dataclass(frozen=True)
class SetupResult:
    setup: Optional[Setup]
    checks: list


def _detect_long(o, h, l, c, p: SetupParams) -> SetupResult:
    n = len(c)
    sw = confirmed_swings(h, l, p.swing_left, p.swing_right)
    attempts = 0
    last_checks: list = []
    if p.sweep_enabled:
        sweeps = list(_take(iter_sweeps(h, l, c, p, sw), p.max_sweep_candidates))
    elif n:
        lo_start = max(0, n - p.sweep_max_age_bars)
        j = lo_start + int(np.argmin(l[lo_start:]))
        sweeps = [Sweep(j, -1, float(l[j]), float(l[j]))]
    else:
        sweeps = []
    if not sweeps:
        return SetupResult(None, [Check("sweep", False, "no qualifying sell-side sweep"),
                                  Check("mss", None), Check("fvg", None),
                                  Check("dealing_range", None), Check("setup_valid", None)])
    for s in sweeps:
        attempts += 1
        checks = [Check("sweep", True if p.sweep_enabled else None,
                        f"bar {s.bar_idx} swept {s.level:.5f} (low {s.extreme:.5f})"
                        if p.sweep_enabled else "disabled: anchor = lowest low")]
        # MSS
        if p.mss_enabled:
            m = find_mss(o, h, l, c, s.bar_idx, left=p.swing_left, right=p.swing_right,
                         close_beyond=p.mss_close_beyond, min_body_ratio=p.mss_min_body_ratio,
                         max_bars_after=p.mss_max_bars_after_sweep, swings=sw)
            checks.append(Check("mss", m is not None,
                                f"bar {m.bar_idx} broke {m.level:.5f}" if m else "no displacement break of last lower high"))
            if m is None:
                last_checks = checks + [Check("fvg", None), Check("dealing_range", None), Check("setup_valid", None)]
                continue
        else:
            m = MSS(s.bar_idx, float("nan"), -1)
            checks.append(Check("mss", None, "disabled"))
        # FVG
        f = find_fvg(h, l, s.bar_idx, m.bar_idx, p)
        checks.append(Check("fvg", f is not None,
                            f"zone [{f.bottom:.5f}, {f.top:.5f}] at bar {f.bar_idx}" if f else "no unmitigated FVG"))
        if f is None:
            last_checks = checks + [Check("dealing_range", None), Check("setup_valid", None)]
            continue
        # dealing range: sweep-leg low .. highest high since the sweep
        leg_low = float(l[s.bar_idx:m.bar_idx + 1].min())
        range_high = float(h[s.bar_idx:n].max())
        mid = (f.top + f.bottom) / 2
        ratio = premium_discount_ratio(mid, leg_low, range_high)
        if p.dr_enabled:
            ok = bool(ratio <= p.dr_max_discount_ratio)
            checks.append(Check("dealing_range", ok, f"FVG midpoint at {ratio:.2f} of range (max {p.dr_max_discount_ratio})"))
        else:
            ok = True
            checks.append(Check("dealing_range", None, "disabled"))
        if not ok:
            last_checks = checks + [Check("setup_valid", None)]
            continue
        # validity: not expired, not invalidated by a close below the leg low
        anchor = max(m.bar_idx, f.bar_idx)
        age = n - 1 - f.bar_idx
        broken = bool((c[m.bar_idx + 1:n] < leg_low).any())
        valid = age <= p.max_setup_age_bars and not broken
        checks.append(Check("setup_valid", valid,
                            f"age {age} bars (max {p.max_setup_age_bars}); closed below leg low: {broken}"))
        if not valid:
            last_checks = checks
            continue
        return SetupResult(Setup("long", s.bar_idx, s.level, leg_low, m.bar_idx, m.level, f.bar_idx,
                                 f.top, f.bottom, leg_low, range_high, float(ratio), anchor), checks)
    return SetupResult(None, last_checks)


def _take(it, k):
    for i, x in enumerate(it):
        if i >= k:
            return
        yield x


def detect_setup(o, h, l, c, direction: str, p: SetupParams) -> SetupResult:
    """Sweep -> MSS -> FVG -> dealing-range setup. Shorts are detected on price-mirrored arrays
    and translated back (buy-side sweep, bearish MSS/FVG, premium)."""
    if direction == "long":
        return _detect_long(np.asarray(o, float), np.asarray(h, float), np.asarray(l, float),
                            np.asarray(c, float), p)
    mo, mh, ml, mc = mirror_ohlc(o, h, l, c)
    r = _detect_long(mo, mh, ml, mc, p)
    for i, ck in enumerate(r.checks):
        r.checks[i] = Check(ck.name, ck.passed, ck.detail.replace("sell-side", "buy-side"))
    if r.setup is None:
        return r
    s = r.setup
    top, bottom = -s.fvg_bottom, -s.fvg_top
    rl, rh = -s.range_high, -s.range_low
    ratio = premium_discount_ratio((top + bottom) / 2, rl, rh)
    return SetupResult(Setup("short", s.sweep_bar, -s.sweep_level, -s.leg_extreme, s.mss_bar,
                             -s.mss_level, s.fvg_bar, top, bottom, rl, rh, float(ratio), s.anchor_bar),
                       r.checks)


# --------------------------------------------------------------------------- trigger
def _trigger_long(o, h, l, c, armed_idx: int, fvg_top: float, fvg_bottom: float,
                  extreme: float, p: TriggerParams) -> list:
    n = len(c)
    cur = n - 1
    if cur < armed_idx:
        return [Check("trigger", False, "no 1m candle closed since the setup armed")]
    seg_c = c[armed_idx:n]
    if (seg_c < extreme).any():
        return [Check("trigger_valid", False, "1m close beyond the sweep/leg extreme: setup invalidated"),
                Check("trigger", None)]
    if p.invalidate_on_close_through_fvg and (seg_c < fvg_bottom).any():
        return [Check("trigger_valid", False, "1m close through the FVG: setup invalidated"),
                Check("trigger", None)]
    checks = [Check("trigger_valid", True, "setup intact")]
    mid = (fvg_top + fvg_bottom) / 2
    if p.mode == "reject_close":
        touched = l[cur] <= fvg_top
        bullish = c[cur] > o[cur]
        above_mid = (c[cur] >= mid) if p.close_beyond_fvg_mid else True
        ok = bool(touched and bullish and above_mid)
        checks.append(Check("trigger", ok, f"touched={bool(touched)} bullish_close={bool(bullish)} close>=mid={bool(above_mid)}"))
    else:  # micro_mss
        touches = np.nonzero(l[armed_idx:n] <= fvg_top)[0]
        if len(touches) == 0:
            checks.append(Check("trigger", False, "FVG not yet retested"))
        else:
            t = armed_idx + int(touches[0])
            m = find_mss(o, h, l, c, t, left=p.swing_left, right=p.swing_right, close_beyond=True,
                         min_body_ratio=p.min_body_ratio, max_bars_after=max(1, n - t))
            ok = m is not None and m.bar_idx == cur
            checks.append(Check("trigger", bool(ok), f"retest at bar {t}; 1m MSS "
                                + (f"at bar {m.bar_idx}" if m else "not formed")))
    return checks


def evaluate_trigger(o, h, l, c, direction: str, armed_idx: int, fvg_top: float,
                     fvg_bottom: float, extreme: float, p: TriggerParams) -> list:
    """1-minute entry trigger for an armed setup. The last array element is the just-closed
    1m candle. Returns checks; the trigger fired iff the check named 'trigger' passed."""
    if direction == "long":
        return _trigger_long(np.asarray(o, float), np.asarray(h, float), np.asarray(l, float),
                             np.asarray(c, float), armed_idx, fvg_top, fvg_bottom, extreme, p)
    mo, mh, ml, mc = mirror_ohlc(o, h, l, c)
    return _trigger_long(mo, mh, ml, mc, armed_idx, -fvg_bottom, -fvg_top, -extreme, p)


# --------------------------------------------------------------------------- confluence
@dataclass(frozen=True)
class SetupInfo:
    tf: str
    setup: Setup
    key: str
    armed_at_ns: int


class ConfluenceEngine:
    """Signal only if session, HTF bias (4h/1h), a setup (15m/5m) and the 1m trigger ALL agree.

    ``evaluate(now_ns, pos1m)`` is called once per closed 1m candle (position ``pos1m``);
    ``now_ns`` is that candle's close time. HTF results are cached per last-visible-candle."""

    def __init__(self, cfg, frames: dict[str, Frame]):
        self.frames = frames
        self.bias_tfs = list(cfg.timeframes.bias)
        self.setup_tfs = list(cfg.timeframes.setup)
        self.trigger_tf = cfg.timeframes.trigger
        self.sess = SessionParams.from_config(cfg)
        self.bias_p = BiasParams.from_config(cfg)
        self.setup_p = SetupParams.from_config(cfg)
        self.trig_p = TriggerParams.from_config(cfg)
        self.w_bias, self.w_setup, self.w_trig = cfg.bias.window_bars, cfg.setup.window_bars, cfg.trigger.window_bars
        self.require_all = cfg.setup.require_all_timeframes
        self.pip = cfg.instrument.pip_size
        self._cache: dict = {}
        self.used: set = set()
        self.stage_counts: Counter = Counter()

    def rebind(self, frames: dict[str, Frame]) -> None:
        self.frames = frames

    def mark_used(self, key: str) -> None:
        self.used.add(key)

    def _bias(self, now_ns: int):
        ns = {tf: self.frames[tf].count_visible(now_ns) for tf in self.bias_tfs}
        key = ("bias",) + tuple(self.frames[tf].last_avail(n) for tf, n in ns.items())
        if key in self._cache:
            return self._cache[key], False
        arrays = {}
        for tf, n in ns.items():
            _, _, h, l, c = self.frames[tf].window(n, self.w_bias)
            arrays[tf] = (h, l, c)
        res = evaluate_bias(arrays, self.bias_p)
        self._cache[key] = res
        return res, True

    def _setup(self, tf: str, now_ns: int, direction: str):
        fr = self.frames[tf]
        n = fr.count_visible(now_ns)
        key = ("setup", tf, fr.last_avail(n), direction)
        if key in self._cache:
            return self._cache[key], False
        start, o, h, l, c = fr.window(n, self.w_setup)
        res = detect_setup(o, h, l, c, direction, self.setup_p)
        info = None
        if res.setup is not None:
            s = res.setup
            info = SetupInfo(tf, s, f"{tf}|{direction}|{int(fr.t[start + s.sweep_bar])}",
                             int(fr.avail[start + s.anchor_bar]))
        self._cache[key] = (res, info)
        return (res, info), True

    def evaluate(self, now_ns: int, pos1m: int) -> Decision:
        checks: list = []
        sc = check_session(now_ns, self.sess)
        checks.append(sc)
        if sc.passed is False:
            self.stage_counts["session"] += 1
            return Decision(now_ns, "session", None, checks)
        bias, fresh = self._bias(now_ns)
        checks.extend(bias.checks)
        if bias.direction is None:
            self.stage_counts["bias"] += 1
            return Decision(now_ns, "bias", None, checks, fresh)
        found = []
        for tf in self.setup_tfs:
            (res, info), f = self._setup(tf, now_ns, bias.direction)
            fresh = fresh or f
            checks.extend(Check(f"setup[{tf}].{c.name}", c.passed, c.detail) for c in res.checks)
            if info is not None:
                found.append(info)
        ok = len(found) == len(self.setup_tfs) if self.require_all else len(found) >= 1
        checks.append(Check("setup_timeframes", ok, f"{len(found)}/{len(self.setup_tfs)} timeframes show a setup"
                            f" (require_all={self.require_all})"))
        if not ok:
            self.stage_counts["setup"] += 1
            return Decision(now_ns, "setup", None, checks, fresh)
        info = max(found, key=lambda i: i.armed_at_ns)
        if info.key in self.used:
            checks.append(Check("setup_unused", False, "this setup was already acted on"))
            self.stage_counts["used"] += 1
            return Decision(now_ns, "used", None, checks, fresh, info.key)
        checks.append(Check("setup_unused", True, info.key))
        f1 = self.frames[self.trigger_tf]
        n1 = pos1m + 1
        start, o, h, l, c = f1.window(n1, self.w_trig)
        armed_abs = int(np.searchsorted(f1.t, info.armed_at_ns, side="left"))
        armed_rel = max(0, armed_abs - start)
        s = info.setup
        if armed_abs >= n1:
            tchecks = [Check("trigger", False, "no 1m candle closed since the setup armed")]
        else:
            tchecks = evaluate_trigger(o, h, l, c, s.direction, armed_rel, s.fvg_top, s.fvg_bottom,
                                       s.leg_extreme, self.trig_p)
        checks.extend(tchecks)
        fired = any(x.name == "trigger" and x.passed for x in tchecks)
        if any(x.name == "trigger_valid" and x.passed is False for x in tchecks):
            self.used.add(info.key)            # permanently invalidated
        if not fired:
            self.stage_counts["trigger"] += 1
            return Decision(now_ns, "trigger", None, checks, fresh, info.key)
        far = s.fvg_bottom if s.direction == "long" else s.fvg_top
        sig = Signal(now_ns, s.direction, info.tf, info.key, float(c[-1]), s.leg_extreme, far,
                     s.fvg_top, s.fvg_bottom, s.range_low, s.range_high,
                     session_name(now_ns, self.sess), None, tuple(checks))
        self.stage_counts["signal"] += 1
        return Decision(now_ns, "signal", sig, checks, fresh, info.key)
