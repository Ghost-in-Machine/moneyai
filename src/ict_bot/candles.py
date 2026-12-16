"""Candle validation, resampling, time alignment and missing-data policy.

Conventions (see README, "Time alignment and look-ahead"):
* Every candle is labelled by its OPEN time (UTC, nanosecond precision).
* A candle of timeframe ``tf`` opened at ``T`` covers ``[T, T+tf)`` and becomes
  *available* (its close is known) at ``available_at = T + tf``.
* Higher-timeframe candles are ALWAYS derived from the 1-minute base series, so
  alignment is guaranteed and there is a single source of truth.
* A consumer standing at time ``now`` may only use candles with
  ``available_at <= now`` (``Frame.count_visible``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

REQUIRED = ["open", "high", "low", "close"]


class CandleError(ValueError):
    """Raised for invalid or unusable candle data."""


def tf_delta(tf: str) -> pd.Timedelta:
    try:
        d = pd.Timedelta(tf)
    except Exception as e:
        raise CandleError(f"invalid timeframe {tf!r}") from e
    if d <= pd.Timedelta(0):
        raise CandleError(f"timeframe must be positive: {tf!r}")
    return d


def ensure_utc_ns_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise CandleError("candles need a DatetimeIndex")
    if df.index.tz is None:
        raise CandleError("naive timestamps are not accepted; localise to a time zone first")
    out = df.copy()
    out.index = df.index.tz_convert("UTC").as_unit("ns")
    out.index.name = "time"
    return out


def validate_candles(df: pd.DataFrame, *, base_tf: str = "1min",
                     invalid_row_policy: str = "fail",
                     duplicate_policy: str = "keep_last") -> tuple[pd.DataFrame, dict]:
    """Validate raw base-timeframe candles. Returns (clean_df, report)."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise CandleError(f"missing required columns: {missing}")
    df = ensure_utc_ns_index(df)
    report = {"rows_in": int(len(df)), "reordered": False, "duplicates_removed": 0,
              "invalid_rows_removed": 0}
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
        report["reordered"] = True
    dup = df.index.duplicated(keep="last")
    if dup.any():
        if duplicate_policy == "fail":
            raise CandleError(f"{int(dup.sum())} duplicate timestamps")
        report["duplicates_removed"] = int(dup.sum())
        df = df[~dup]
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    o, h, l, c = (df[x] for x in REQUIRED)
    bad = (o.isna() | h.isna() | l.isna() | c.isna() | (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)
           | (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l))
    if bad.any():
        if invalid_row_policy == "fail":
            first = df.index[bad.to_numpy()][:3].tolist()
            raise CandleError(f"{int(bad.sum())} invalid OHLC rows (NaN, <=0, or high/low inconsistent); "
                              f"first at {first}")
        report["invalid_rows_removed"] = int(bad.sum())
        df = df[~bad]
    step = tf_delta(base_tf).value
    if len(df) and (df.index.asi8 % step != 0).any():
        raise CandleError(f"timestamps not aligned to the {base_tf} boundary")
    report["rows_out"] = int(len(df))
    return df, report


def find_gaps(df: pd.DataFrame, base_tf: str = "1min",
              market_closed_gap_minutes: int = 120) -> pd.DataFrame:
    """List gaps between consecutive candles. ``kind`` is 'market_closed' for gaps of at
    least ``market_closed_gap_minutes`` (weekends/holidays), otherwise 'intra_session'."""
    cols = ["start", "end", "missing_bars", "kind"]
    if len(df) < 2:
        return pd.DataFrame(columns=cols)
    b = tf_delta(base_tf)
    idx = df.index
    diffs = idx[1:] - idx[:-1]
    mask = diffs > b
    if not mask.any():
        return pd.DataFrame(columns=cols)
    starts = idx[:-1][mask]
    ends = idx[1:][mask]
    miss = (diffs[mask] // b) - 1
    kind = np.where(diffs[mask] >= pd.Timedelta(minutes=market_closed_gap_minutes),
                    "market_closed", "intra_session")
    return pd.DataFrame({"start": starts, "end": ends, "missing_bars": miss.astype(int), "kind": kind})


def apply_missing_policy(df: pd.DataFrame, *, policy: str = "drop", base_tf: str = "1min",
                         max_ffill_bars: int = 3,
                         market_closed_gap_minutes: int = 120) -> tuple[pd.DataFrame, dict]:
    """Missing-data policy for the base series.

    drop  : leave gaps as they are (no invented prices). Resampled bars built from too few
            constituent candles are dropped later (see ``resample_ohlc``).
    ffill : fill SHORT intra-session gaps (<= max_ffill_bars) with flat synthetic candles
            (O=H=L=C=previous close, volume 0, synthetic=True). Longer gaps and
            market-closed gaps are never filled.
    fail  : raise if any intra-session gap exists.
    """
    gaps = find_gaps(df, base_tf, market_closed_gap_minutes)
    intra = gaps[gaps["kind"] == "intra_session"] if len(gaps) else gaps
    info = {"gaps_total": int(len(gaps)), "gaps_intra_session": int(len(intra)),
            "missing_bars_intra_session": int(intra["missing_bars"].sum()) if len(intra) else 0,
            "filled_bars": 0, "policy": policy}
    out = df.copy()
    out["synthetic"] = False
    if policy == "fail":
        if len(intra):
            raise CandleError(f"{len(intra)} intra-session gaps and missing_data_policy=fail")
    elif policy == "ffill" and len(intra):
        b = tf_delta(base_tf)
        rows = []
        for _, g in intra[intra["missing_bars"] <= max_ffill_bars].iterrows():
            prev_close = float(df.loc[g["start"], "close"])
            idx = pd.date_range(g["start"] + b, periods=int(g["missing_bars"]), freq=b)
            rows.append(pd.DataFrame({"open": prev_close, "high": prev_close, "low": prev_close,
                                      "close": prev_close, "volume": 0.0, "synthetic": True}, index=idx))
        if rows:
            filler = pd.concat(rows)
            if "spread" in out.columns:
                filler["spread"] = out["spread"].reindex(filler.index, method="ffill")
            out = pd.concat([out, filler]).sort_index()
            out.index.name = "time"
            info["filled_bars"] = int(len(filler))
    return out, info


def resample_ohlc(df: pd.DataFrame, tf: str, *, base_tf: str = "1min", offset: str = "0min",
                  min_coverage: float = 0.8) -> pd.DataFrame:
    """Resample base candles to ``tf`` (label=left, closed=left).

    Output columns: open, high, low, close, volume, n_src, coverage, available_at.
    Buckets with no data are dropped; buckets with ``coverage < min_coverage`` are dropped
    (never silently patched). ``offset`` shifts the bucket anchor (e.g. "1h" makes 4h
    bars start at 01:00, 05:00, ... UTC).
    """
    d, b = tf_delta(tf), tf_delta(base_tf)
    if d % b != pd.Timedelta(0):
        raise CandleError(f"{tf} is not a multiple of {base_tf}")
    cols = ["open", "high", "low", "close", "volume"]
    if d == b:
        out = df[cols].copy()
        out["n_src"] = 1
        out["coverage"] = 1.0
    else:
        r = df.resample(d, closed="left", label="left", offset=pd.Timedelta(offset))
        out = r.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        out["n_src"] = r["close"].count()
        out = out[out["n_src"] > 0].copy()
        out["coverage"] = out["n_src"] / int(d // b)
        out = out[out["coverage"] >= min_coverage]
    out.index = out.index.as_unit("ns")
    out.index.name = "time"
    out["available_at"] = out.index + d
    return out


class Frame:
    """Numpy view of one timeframe with availability-aware access."""

    def __init__(self, tf: str, df: pd.DataFrame):
        self.tf = tf
        self.df = df
        self.o = df["open"].to_numpy(float)
        self.h = df["high"].to_numpy(float)
        self.l = df["low"].to_numpy(float)
        self.c = df["close"].to_numpy(float)
        self.t = df.index.asi8.astype(np.int64)                 # open time, ns
        self.avail = self.t + tf_delta(tf).value                 # close time, ns
        self.spread = df["spread"].to_numpy(float) if "spread" in df.columns else None

    def __len__(self) -> int:
        return len(self.t)

    def count_visible(self, now_ns: int) -> int:
        """Number of candles whose close is known at ``now_ns`` (available_at <= now)."""
        return int(np.searchsorted(self.avail, now_ns, side="right"))

    def last_avail(self, n: int) -> int:
        return int(self.avail[n - 1]) if n > 0 else -1

    def window(self, n: int, size: int):
        start = max(0, n - size)
        return start, self.o[start:n], self.h[start:n], self.l[start:n], self.c[start:n]


def build_timeframes(df1m: pd.DataFrame, tfs: list[str], *, base_tf: str = "1min",
                     offset: str = "0min", min_coverage: float = 0.8) -> dict[str, Frame]:
    frames = {}
    for tf in dict.fromkeys(list(tfs) + [base_tf]):
        frames[tf] = Frame(tf, resample_ohlc(df1m, tf, base_tf=base_tf, offset=offset,
                                             min_coverage=min_coverage))
    return frames


def check_alignment(frame: Frame, offset: str = "0min") -> bool:
    """True if every candle opens on a tf-boundary (relative to ``offset``)."""
    step = tf_delta(frame.tf).value
    off = pd.Timedelta(offset).value
    return bool(((frame.t - off) % step == 0).all())
