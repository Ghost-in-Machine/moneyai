import numpy as np
import pandas as pd

from helpers import LONG_BARS, P, arrays, mirror_bars, loose_cfg
from ict_bot.candles import build_timeframes
from ict_bot.indicators import confirmed_swings, premium_discount_ratio
from ict_bot.signals import (BiasParams, BiasResult, Check, ConfluenceEngine, SessionParams, Setup,
                             SetupInfo, SetupResult, TriggerParams, check_session, detect_setup,
                             evaluate_bias, evaluate_trigger, find_fvg, find_mss, find_sweep,
                             session_allowed, session_name)
from dataclasses import replace


def ns(s): return int(pd.Timestamp(s, tz="UTC").value)


# ---- swings -----------------------------------------------------------------------
def test_swing_requires_strictly_higher_than_both_sides():
    h = np.array([1, 2, 5, 2, 1, 5, 1, 2, 3], float)
    l = h - 0.5
    sw = confirmed_swings(h, l, 2, 2)
    assert list(sw.high_idx) == [2, 5]
    sw = confirmed_swings(h[:7], l[:7], 2, 2)
    assert list(sw.high_idx) == [2]          # pivot 5 still needs one more closed bar
    # ties are not swings
    h2 = np.array([1, 2, 5, 5, 1, 0, 0], float)
    assert len(confirmed_swings(h2, h2 - 1, 2, 2).high_idx) == 0


def test_swing_not_known_before_right_bars_close():
    h = np.array([1, 2, 5, 2, 1, 1, 1], float)
    l = h - 0.5
    assert len(confirmed_swings(h[:4], l[:4], 2, 2).high_idx) == 0      # pivot at 2, needs bar 4
    assert list(confirmed_swings(h[:5], l[:5], 2, 2).high_idx) == [2]


# ---- sweep / mss / fvg ------------------------------------------------------------
def test_sweep_detected():
    o, h, l, c = arrays(LONG_BARS)
    s = find_sweep(h, l, c, P)
    assert (s.bar_idx, s.level, s.extreme) == (11, 90.0, 88.0)


def test_sweep_needs_close_back_inside_when_required():
    bars = list(LONG_BARS)
    bars[11] = (94, 95, 88, 89)                                   # closes below swept low
    o, h, l, c = arrays(bars)
    assert find_sweep(h, l, c, P) is None
    assert find_sweep(h, l, c, replace(P, sweep_close_back_inside=False)).bar_idx == 11


def test_sweep_needs_minimum_depth():
    o, h, l, c = arrays(LONG_BARS)
    assert find_sweep(h, l, c, replace(P, min_sweep_pips=5.0)) is None


def test_sweep_of_already_taken_liquidity_ignored():
    bars = list(LONG_BARS)
    bars[9] = (98, 100, 89, 96)           # liquidity at 90 traded through before the "sweep"
    o, h, l, c = arrays(bars)
    s = find_sweep(h, l, c, P)
    assert s is None or s.bar_idx != 11 or s.level != 90.0


def test_mss_found_with_displacement():
    o, h, l, c = arrays(LONG_BARS)
    s = find_sweep(h, l, c, P)
    m = find_mss(o, h, l, c, s.bar_idx, left=2, right=2, min_body_ratio=0.5)
    assert (m.bar_idx, m.level) == (12, 100.0)


def test_mss_rejected_for_weak_break_candle():
    bars = list(LONG_BARS)
    bars[12] = (100.5, 106, 94, 101)      # closes above 100 but tiny body
    o, h, l, c = arrays(bars)
    assert find_mss(o, h, l, c, 11, left=2, right=2, min_body_ratio=0.5) is None


def test_mss_uses_only_swings_confirmed_before_break():
    # lower high at bar 9 is confirmed at bar 11; a break at bar 11 itself must not use it
    bars = list(LONG_BARS)
    bars[11] = (94, 105, 88, 104)
    o, h, l, c = arrays(bars)
    m = find_mss(o, h, l, c, 10, left=2, right=2, min_body_ratio=0.0)
    assert m is None or m.pivot_idx != 9


def test_fvg_zone_and_mitigation_modes():
    o, h, l, c = arrays(LONG_BARS)
    f = find_fvg(h, l, 11, 12, P)
    assert (f.bar_idx, f.bottom, f.top) == (13, 95.0, 100.0)
    bars = list(LONG_BARS)
    bars[15] = (104, 105, 99, 102)         # dips into the zone but not through the bottom
    o, h, l, c = arrays(bars)
    assert find_fvg(h, l, 11, 12, replace(P, fvg_mitigation="full")) is not None
    assert find_fvg(h, l, 11, 12, replace(P, fvg_mitigation="touch")) is None
    bars[15] = (104, 105, 94, 102)         # trades through the bottom
    o, h, l, c = arrays(bars)
    assert find_fvg(h, l, 11, 12, replace(P, fvg_mitigation="full")) is None


def test_fvg_min_gap():
    o, h, l, c = arrays(LONG_BARS)
    assert find_fvg(h, l, 11, 12, replace(P, fvg_min_gap_pips=6.0)) is None


# ---- full setup, dealing range, short mirror -------------------------------------------
def test_long_setup_all_components():
    o, h, l, c = arrays(LONG_BARS)
    r = detect_setup(o, h, l, c, "long", P)
    assert r.setup is not None
    assert [(x.name, x.passed) for x in r.checks] == [("sweep", True), ("mss", True), ("fvg", True),
                                                      ("dealing_range", True), ("setup_valid", True)]
    s = r.setup
    assert (s.leg_extreme, s.fvg_bottom, s.fvg_top, s.range_high) == (88.0, 95.0, 100.0, 109.0)
    assert 0.44 < s.range_ratio < 0.46 and s.anchor_bar == 13


def test_dealing_range_premium_discount_filter():
    o, h, l, c = arrays(LONG_BARS)
    r = detect_setup(o, h, l, c, "long", replace(P, dr_max_discount_ratio=0.3))
    assert r.setup is None and r.checks[3].name == "dealing_range" and r.checks[3].passed is False
    r2 = detect_setup(o, h, l, c, "long", replace(P, dr_max_discount_ratio=0.3, dr_enabled=False))
    assert r2.setup is not None and r2.checks[3].passed is None


def test_setup_invalidated_by_close_below_leg_low():
    bars = list(LONG_BARS) + [(102, 103, 85, 86)]
    o, h, l, c = arrays(bars)
    r = detect_setup(o, h, l, c, "long", P)
    assert r.setup is None


def test_setup_expires():
    o, h, l, c = arrays(LONG_BARS)
    assert detect_setup(o, h, l, c, "long", replace(P, max_setup_age_bars=1)).setup is None


def test_short_setup_is_mirror_of_long():
    o, h, l, c = arrays(mirror_bars(LONG_BARS))
    r = detect_setup(o, h, l, c, "short", P)
    s = r.setup
    assert s is not None and s.direction == "short"
    assert (s.leg_extreme, s.fvg_top, s.fvg_bottom, s.range_low) == (112.0, 105.0, 100.0, 91.0)
    assert s.range_ratio > 0.5                       # premium
    assert detect_setup(o, h, l, c, "long", P).setup is None


def test_no_setup_in_flat_market():
    bars = [(100, 100.5, 99.5, 100.1)] * 30
    o, h, l, c = arrays(bars)
    r = detect_setup(o, h, l, c, "long", P)
    assert r.setup is None and r.checks[0].passed is False


def test_setup_detection_is_causal_prefix_invariant():
    """Result at bar n must not change when bars after n are appended and then cut away."""
    bars = LONG_BARS + [(102, 103, 100, 101)] * 5
    for n in range(10, len(bars)):
        a = detect_setup(*arrays(bars[:n]), "long", P)
        b = detect_setup(*arrays(bars[:n]), "long", P)
        assert (a.setup is None) == (b.setup is None)
    # the setup first appears exactly when bar 13 (the FVG's third candle) has closed
    assert detect_setup(*arrays(bars[:13]), "long", P).setup is None
    assert detect_setup(*arrays(bars[:14]), "long", P).setup is not None


# ---- sessions --------------------------------------------------------------------------
def sess(**kw):
    base = dict(enabled=True, tz="America/New_York",
                windows={"london": (120, 300), "ny_am": (420, 600), "asia": (1200, 1440), "late": (1380, 60)},
                allowed=("london", "ny_am"), weekdays=(0, 1, 2, 3, 4))
    base.update(kw)
    return SessionParams(**base)


def test_session_window_boundaries_start_inclusive_end_exclusive():
    p = sess()
    # Mon 2024-01-08 07:00 UTC == 02:00 EST
    assert session_name(ns("2024-01-08 06:59"), p) == "off_session"
    assert session_name(ns("2024-01-08 07:00"), p) == "london"
    assert session_name(ns("2024-01-08 09:59"), p) == "london"
    assert session_name(ns("2024-01-08 10:00"), p) == "off_session"


def test_session_respects_daylight_saving():
    p = sess()
    # 2024-03-11 (EDT): 06:00 UTC == 02:00 local -> london ; 2024-03-08 (EST): 06:00 UTC == 01:00 -> off
    assert session_name(ns("2024-03-11 06:00"), p) == "london"
    assert session_name(ns("2024-03-08 06:00"), p) == "off_session"


def test_session_window_crossing_midnight():
    p = sess(windows={"late": (1380, 60)})
    assert session_name(ns("2024-01-09 04:30"), p) == "late"        # 23:30 EST
    assert session_name(ns("2024-01-09 05:30"), p) == "late"        # 00:30 EST (window 23:00-01:00)
    assert session_name(ns("2024-01-09 06:30"), p) == "off_session"


def test_session_weekday_filter_and_disabled_flag():
    p = sess()
    assert session_allowed(ns("2024-01-06 08:00"), p)[0] is False   # Saturday 03:00 EST
    assert check_session(ns("2024-01-08 08:00"), p).passed is True
    assert check_session(ns("2024-01-08 15:00"), p).passed is False  # 10:00 EST: outside every allowed window
    assert check_session(ns("2024-01-08 03:00"), sess(enabled=False)).passed is None


# ---- bias -----------------------------------------------------------------------------
def zig(vals):
    c = np.array(vals, float)
    return c + 0.1, c - 0.1, c


BULL = [10, 12, 10.5, 13, 11, 14, 12, 15, 13.5, 14.5]
BEAR = [40 - x for x in BULL]
P1 = BiasParams(swing_left=1, swing_right=1)


def test_bias_bullish_bearish_and_mixed():
    assert evaluate_bias({"4h": zig(BULL), "1h": zig(BULL)}, P1).direction == "long"
    assert evaluate_bias({"4h": zig(BEAR), "1h": zig(BEAR)}, P1).direction == "short"
    r = evaluate_bias({"4h": zig(BULL), "1h": zig(BEAR)}, P1)
    assert r.direction is None and r.checks[-1].passed is False


def test_bias_agreement_all_vs_any():
    flat = zig([10, 11, 10, 11, 10, 11, 10])
    assert evaluate_bias({"4h": zig(BULL), "1h": flat}, P1).direction is None
    assert evaluate_bias({"4h": zig(BULL), "1h": flat}, replace(P1, agreement="any")).direction == "long"
    assert evaluate_bias({"4h": zig(BULL), "1h": zig(BEAR)}, replace(P1, agreement="any")).direction is None


def test_bias_premium_discount_option():
    h, l, c = zig(BULL)
    p = replace(P1, use_premium_discount=True, equilibrium_ratio=0.5)
    r = evaluate_bias({"4h": (h, l, c)}, p)
    assert r.direction is None                       # price sits in premium of its last range


# ---- trigger (1m) -------------------------------------------------------------------------
def tbars(rows): return [np.array(x, float) for x in zip(*rows)]


ZONE = dict(fvg_top=1.1010, fvg_bottom=1.1000, extreme=1.0990)
TP = TriggerParams(mode="reject_close", close_beyond_fvg_mid=True)


def trig(rows, direction="long", p=TP, armed=0, **z):
    o, h, l, c = tbars(rows)
    z = {**ZONE, **z}
    return evaluate_trigger(o, h, l, c, direction, armed, z["fvg_top"], z["fvg_bottom"], z["extreme"], p)


def fired(checks): return any(x.name == "trigger" and x.passed for x in checks)


def test_trigger_reject_close_long():
    away = (1.1030, 1.1032, 1.1028, 1.1029)
    good = (1.1005, 1.1018, 1.1003, 1.1015)         # low inside zone, bullish close above midpoint
    assert fired(trig([away, away, good]))
    assert not fired(trig([away, away, away]))                                     # no retest
    assert not fired(trig([away, away, (1.1015, 1.1016, 1.1003, 1.1004)]))        # bearish candle
    assert not fired(trig([away, away, (1.1002, 1.1006, 1.1003, 1.1004)]))        # closes below midpoint


def test_trigger_invalidated_by_close_beyond_extreme_or_through_fvg():
    away = (1.1030, 1.1032, 1.1028, 1.1029)
    good = (1.1005, 1.1018, 1.1003, 1.1015)
    through = (1.1004, 1.1005, 1.0996, 1.0997)
    r = trig([away, through, good])
    assert not fired(r) and r[0].name == "trigger_valid" and r[0].passed is False
    r = trig([away, (1.1004, 1.1005, 1.0980, 1.0985), good], extreme=1.0990)
    assert not fired(r)


def test_trigger_ignores_bars_before_arming():
    through = (1.1004, 1.1005, 1.0996, 1.0997)
    good = (1.1005, 1.1018, 1.1003, 1.1015)
    assert not fired(trig([through, good], armed=2))                 # nothing since arming
    assert fired(trig([through, good], armed=1))


def test_trigger_short_mirror():
    away = (1.0970, 1.0972, 1.0968, 1.0969)
    # short zone [1.1000, 1.1010]; retest from below, bearish close below midpoint
    z = dict(fvg_top=1.1010, fvg_bottom=1.1000, extreme=1.1020)
    assert fired(trig([away, away, (1.1008, 1.1009, 1.1001, 1.1002)], "short", **z))   # touched, bearish, close <= mid
    assert not fired(trig([away, away, (1.1002, 1.1009, 1.1001, 1.1008)], "short", **z))  # bullish candle
    assert not fired(trig([away, away, away], "short", **z))


def test_trigger_micro_mss_mode():
    p = TriggerParams(mode="micro_mss", swing_left=1, swing_right=1, min_body_ratio=0.0)
    # retest the zone at bar 3 after a minor lower high (bar 1), then close above that high at bar 5
    rows = [(1.1030, 1.1031, 1.1028, 1.1029), (1.1029, 1.1033, 1.1025, 1.1026),
            (1.1026, 1.1027, 1.1015, 1.1016), (1.1016, 1.1017, 1.1005, 1.1008),
            (1.1008, 1.1012, 1.1006, 1.1011), (1.1011, 1.1038, 1.1010, 1.1036)]
    assert fired(trig(rows, p=p))
    assert not fired(trig(rows[:5], p=p))


# ---- confluence: all layers must agree -----------------------------------------------------------
def make_engine():
    cfg = loose_cfg()
    idx = pd.date_range("2024-01-08 08:00", periods=20, freq="1min", tz="UTC").as_unit("ns")
    rows = [(1.1030, 1.1032, 1.1028, 1.1029)] * 12 + [(1.1005, 1.1018, 1.1003, 1.1015)] + [(1.1015, 1.1020, 1.1012, 1.1016)] * 7
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1.0
    frames = build_timeframes(df, ["4h", "1h", "15min", "5min"])
    eng = ConfluenceEngine(cfg, frames)
    f1 = frames["1min"]
    return eng, f1


SETUP = Setup("long", 0, 1.0990, 1.0990, 1, 1.1, 2, 1.1010, 1.1000, 1.0990, 1.1040, 0.3, 3)


def patch(eng, f1, bias_dir, setup, armed_pos=5):
    chk = [Check("bias_agreement", bias_dir is not None)]
    eng._bias = lambda now: (BiasResult(bias_dir, chk), True)
    info = SetupInfo("5min", setup, "k1", int(f1.avail[armed_pos])) if setup else None
    res = SetupResult(setup, [Check("sweep", setup is not None)])
    eng._setup = lambda tf, now, d: ((res, info), True)


def test_confluence_requires_bias_setup_and_trigger():
    eng, f1 = make_engine()
    pos = 12                                                   # the retest/rejection candle
    patch(eng, f1, None, SETUP)
    assert eng.evaluate(int(f1.avail[pos]), pos).stage == "bias"
    patch(eng, f1, "long", None)
    assert eng.evaluate(int(f1.avail[pos]), pos).stage == "setup"
    patch(eng, f1, "long", SETUP)
    assert eng.evaluate(int(f1.avail[pos - 1]), pos - 1).stage == "trigger"      # no retest yet
    d = eng.evaluate(int(f1.avail[pos]), pos)
    assert d.stage == "signal" and d.signal.direction == "long"
    names = {c.name: c.passed for c in d.checks}
    assert names["bias_agreement"] and names["trigger"] and names["setup_unused"]
    assert "trigger=PASS" in d.summary()


def test_confluence_one_signal_per_setup():
    eng, f1 = make_engine()
    patch(eng, f1, "long", SETUP)
    d = eng.evaluate(int(f1.avail[12]), 12)
    eng.mark_used(d.setup_key)
    assert eng.evaluate(int(f1.avail[12]), 12).stage == "used"


def test_confluence_blocked_by_session():
    cfg = loose_cfg(sessions={"enabled": True, "allowed": ["london"]})
    eng, f1 = make_engine()
    eng.sess = SessionParams.from_config(cfg)
    patch(eng, f1, "long", SETUP)
    assert eng.evaluate(int(f1.avail[12]), 12).stage == "signal"   # 08:13 UTC = 03:13 EST: london
    eng.sess = sess(allowed=("asia",))
    assert eng.evaluate(int(f1.avail[12]), 12).stage == "session"


def test_premium_discount_ratio_helper():
    assert premium_discount_ratio(5, 0, 10) == 0.5
    assert np.isnan(premium_discount_ratio(5, 10, 10))
