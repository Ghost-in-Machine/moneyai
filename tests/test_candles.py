import numpy as np
import pandas as pd
import pytest

from ict_bot.candles import (CandleError, Frame, apply_missing_policy, build_timeframes, check_alignment,
                             find_gaps, resample_ohlc, validate_candles)


def mk(start="2024-01-08 00:00", n=60, tz="UTC", price=1.1, drop=()):
    idx = pd.date_range(start, periods=n, freq="1min", tz=tz)
    c = price + np.arange(n) * 0.0001
    df = pd.DataFrame({"open": c - 0.00005, "high": c + 0.0001, "low": c - 0.0001, "close": c, "volume": 1.0}, index=idx)
    return df.drop(df.index[list(drop)]) if drop else df


# ---- validation ----------------------------------------------------------------------
def test_naive_timestamps_rejected():
    df = mk().tz_localize(None)
    with pytest.raises(CandleError, match="naive"):
        validate_candles(df)


def test_non_utc_input_converted_to_utc():
    df, _ = validate_candles(mk(tz="America/New_York"))
    assert str(df.index.tz) == "UTC"


def test_invalid_ohlc_fail_or_drop():
    df = mk()
    df.iloc[5, df.columns.get_loc("high")] = df.iloc[5]["low"] - 0.001
    with pytest.raises(CandleError, match="invalid OHLC"):
        validate_candles(df)
    out, rep = validate_candles(df, invalid_row_policy="drop")
    assert len(out) == 59 and rep["invalid_rows_removed"] == 1
    nan = mk(); nan.iloc[3, 0] = np.nan
    with pytest.raises(CandleError):
        validate_candles(nan)
    neg = mk(); neg.iloc[3, 2] = -1.0
    with pytest.raises(CandleError):
        validate_candles(neg)


def test_duplicates_and_ordering():
    df = mk()
    dup = pd.concat([df, df.iloc[[10]]])
    with pytest.raises(CandleError, match="duplicate"):
        validate_candles(dup, duplicate_policy="fail")
    out, rep = validate_candles(dup.iloc[::-1])
    assert out.index.is_monotonic_increasing and rep["duplicates_removed"] == 1 and rep["reordered"]


def test_unaligned_timestamps_rejected():
    df = mk()
    df.index = df.index + pd.Timedelta(seconds=7)
    with pytest.raises(CandleError, match="aligned"):
        validate_candles(df)


def test_missing_columns():
    with pytest.raises(CandleError, match="missing required"):
        validate_candles(mk().drop(columns=["close"]))


# ---- missing data -------------------------------------------------------------------
def test_gap_classification():
    df = mk(n=400, drop=list(range(10, 14)) + list(range(100, 300)))
    g = find_gaps(df, "1min", market_closed_gap_minutes=120)
    assert list(g["missing_bars"]) == [4, 200] and list(g["kind"]) == ["intra_session", "market_closed"]


def test_missing_policy_drop_leaves_gap_untouched():
    df = mk(drop=[10, 11])
    out, info = apply_missing_policy(df, policy="drop")
    assert len(out) == 58 and info["filled_bars"] == 0 and not out["synthetic"].any()


def test_missing_policy_ffill_short_gaps_only():
    df = mk(n=400, drop=[10, 11, 100, 101, 102, 103, 104, 105] + list(range(200, 380)))
    out, info = apply_missing_policy(df, policy="ffill", max_ffill_bars=3, market_closed_gap_minutes=120)
    assert info["filled_bars"] == 2                      # 2-bar gap filled; 6-bar gap and closed gap not
    syn = out[out["synthetic"]]
    assert len(syn) == 2 and (syn["volume"] == 0).all()
    assert (syn["open"] == syn["high"]).all() and (syn["open"] == syn["low"]).all()
    prev_close = df.loc[df.index[df.index < syn.index[0]][-1], "close"]
    assert (syn["close"] == prev_close).all()


def test_missing_policy_fail():
    with pytest.raises(CandleError):
        apply_missing_policy(mk(drop=[10]), policy="fail")
    apply_missing_policy(mk(n=400, drop=list(range(10, 300))), policy="fail", market_closed_gap_minutes=120)


# ---- resampling & alignment -------------------------------------------------------------
def test_resample_ohlcv_values_and_availability():
    df = mk(n=30)
    r = resample_ohlc(df, "15min")
    assert len(r) == 2
    first = r.iloc[0]
    assert first["open"] == df["open"].iloc[0] and first["close"] == df["close"].iloc[14]
    assert first["high"] == df["high"].iloc[:15].max() and first["low"] == df["low"].iloc[:15].min()
    assert first["volume"] == 15 and first["n_src"] == 15
    assert r.index[0] == pd.Timestamp("2024-01-08 00:00", tz="UTC")           # label = left (open time)
    assert first["available_at"] == pd.Timestamp("2024-01-08 00:15", tz="UTC")  # known only at close


def test_low_coverage_bars_dropped_not_patched():
    df = mk(n=30, drop=list(range(0, 8)))                                   # first 15m bucket has 7/15
    r = resample_ohlc(df, "15min", min_coverage=0.8)
    assert list(r.index) == [pd.Timestamp("2024-01-08 00:15", tz="UTC")]
    assert len(resample_ohlc(df, "15min", min_coverage=0.4)) == 2


def test_htf_offset_anchors_buckets():
    df = mk(start="2024-01-08 00:00", n=600)
    r = resample_ohlc(df, "4h", offset="1h", min_coverage=0.1)
    assert r.index[0] == pd.Timestamp("2024-01-07 21:00", tz="UTC")
    assert all(((t.hour - 1) % 4 == 0) for t in r.index)


def test_all_timeframes_aligned_to_boundaries():
    df = mk(start="2024-01-08 00:00", n=1500)
    fr = build_timeframes(df, ["4h", "1h", "15min", "5min"])
    for tf, f in fr.items():
        assert check_alignment(f), tf
    assert check_alignment(build_timeframes(df, ["4h"], offset="1h")["4h"], "1h")


def test_visibility_uses_close_time_not_open_time():
    df = mk(n=120)
    f = build_timeframes(df, ["1h"])["1h"]
    open0 = int(f.t[0]); close0 = int(f.avail[0])
    assert f.count_visible(close0 - 1) == 0               # still forming
    assert f.count_visible(close0) == 1
    assert f.count_visible(open0) == 0


def test_resampled_complete_bars_identical_when_future_is_cut():
    df = mk(n=600)
    full = resample_ohlc(df, "1h")
    cut_t = df.index[299]                                  # data known up to 04:59
    part = resample_ohlc(df[df.index <= cut_t], "1h")
    done = full[full["available_at"] <= cut_t + pd.Timedelta(minutes=1)]
    pd.testing.assert_frame_equal(done, part[part["available_at"] <= cut_t + pd.Timedelta(minutes=1)])


def test_incomplete_last_bucket_is_not_visible():
    df = mk(n=100)                                         # last 1h bucket (01:00-02:00) is partial
    f = build_timeframes(df, ["1h"], min_coverage=0.1)["1h"]
    now = int(df.index[-1].value) + 60 * 10**9
    assert f.count_visible(now) == 1


def test_resample_rejects_non_multiple():
    with pytest.raises(CandleError):
        resample_ohlc(mk(), "90s")
