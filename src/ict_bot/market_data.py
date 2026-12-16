"""Market-data input: CSV reader, optional MT5 read-only reader, synthetic demo data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .candles import CandleError


def load_csv(path: str, *, timestamp_column: str = "timestamp", tz: str = "UTC",
             start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read 1-minute candles from CSV. Required columns: timestamp + open/high/low/close;
    optional: volume, spread (price units). Naive timestamps are interpreted in ``tz`` and
    converted to UTC (ambiguous/non-existent DST times raise)."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    col = timestamp_column.lower()
    if col not in df.columns:
        raise CandleError(f"timestamp column {timestamp_column!r} not found in {path}")
    raw = df.pop(col)
    if pd.api.types.is_numeric_dtype(raw):
        ts = pd.to_datetime(raw, unit="s", utc=True)
    else:
        ts = pd.to_datetime(raw)
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(tz, ambiguous="raise", nonexistent="raise")
    df.index = pd.DatetimeIndex(ts).tz_convert("UTC").as_unit("ns")
    df.index.name = "time"
    if start:
        df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df[df.index < pd.Timestamp(end, tz="UTC")]
    return df


class MT5MarketData:
    """Read-only MT5 candle reader (requires the optional MetaTrader5 package, Windows).
    Never places orders. MT5 timestamps are in broker SERVER time; set
    data.mt5.server_utc_offset_hours so they are converted to true UTC."""

    def __init__(self, symbol: str, server_utc_offset_hours: float = 0.0, history_bars: int = 20000):
        self.symbol, self.offset, self.bars = symbol, server_utc_offset_hours, history_bars
        self._mt5 = None

    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore
        except ImportError as e:
            raise RuntimeError("MetaTrader5 package not installed (pip install 'ict-bot[mt5]'; Windows only)") from e
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        if not mt5.symbol_select(self.symbol, True):
            raise RuntimeError(f"cannot select symbol {self.symbol}")
        self._mt5 = mt5

    def close(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    def fetch_recent(self) -> pd.DataFrame:
        """Most recent CLOSED 1-minute candles (start position 1 skips the forming candle)."""
        mt5 = self._mt5
        if mt5 is None:
            raise RuntimeError("call connect() first")
        rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M1, 1, self.bars)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"no rates returned: {mt5.last_error()}")
        df = pd.DataFrame(rates)
        point = mt5.symbol_info(self.symbol).point
        ts = pd.to_datetime(df["time"], unit="s", utc=True) - pd.Timedelta(hours=self.offset)
        out = pd.DataFrame({"open": df["open"], "high": df["high"], "low": df["low"],
                            "close": df["close"], "volume": df["tick_volume"],
                            "spread": df["spread"] * point})
        out.index = pd.DatetimeIndex(ts).as_unit("ns")
        out.index.name = "time"
        return out


def generate_synthetic_candles(start: str = "2024-01-01", days: int = 40, seed: int = 7,
                               price0: float = 1.10, pip: float = 0.0001) -> pd.DataFrame:
    """SYNTHETIC random-walk 1-minute candles (Mon-Fri, 24h) for demos and tests ONLY.
    Results on this data say nothing about real markets."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 1440, freq="1min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    n = len(idx)
    hour = idx.hour.to_numpy()
    vol = 0.35 * (1 + 1.5 * np.isin(hour, [7, 8, 9, 12, 13, 14]))
    regime = np.repeat(rng.normal(0, 0.06, n // 90 + 1), 90)[:n]
    ret = regime + rng.normal(0, 1, n) * vol
    close = price0 + np.cumsum(ret) * pip
    open_ = np.concatenate([[price0], close[:-1]])
    hi = np.maximum(open_, close) + np.abs(rng.normal(0, 0.4, n)) * vol * pip
    lo = np.minimum(open_, close) - np.abs(rng.normal(0, 0.4, n)) * vol * pip
    df = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close,
                       "volume": rng.integers(50, 500, n).astype(float)}, index=idx.as_unit("ns"))
    df.index.name = "time"
    return df
