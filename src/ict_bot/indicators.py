"""Shared calculations: confirmed swings and small helpers (all causal)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class Swings:
    """Confirmed swing pivots. A pivot at bar ``i`` is only *known* at bar ``i + right``."""
    high_idx: np.ndarray
    high_price: np.ndarray
    low_idx: np.ndarray
    low_price: np.ndarray
    right: int


def confirmed_swings(high, low, left: int, right: int) -> Swings:
    """Fractal swings. Bar i is a swing high iff high[i] is STRICTLY greater than the
    ``left`` bars before and the ``right`` bars after it (ties are not swings). Swing lows
    mirror this. The pivot is confirmed at bar ``i + right``: callers standing at bar k must
    only use pivots with ``idx + right <= k`` (this module never looks beyond the arrays
    passed in, so truncating the arrays is equivalent to standing at the last bar)."""
    if left < 1 or right < 1:
        raise ValueError("left and right must be >= 1")
    h = np.asarray(high, float)
    l = np.asarray(low, float)
    w = left + right + 1
    e_i, e_f = np.array([], dtype=int), np.array([], dtype=float)
    if len(h) < w:
        return Swings(e_i, e_f, e_i.copy(), e_f.copy(), right)
    others = np.ones(w, bool)
    others[left] = False
    hv, lv = sliding_window_view(h, w), sliding_window_view(l, w)
    is_high = hv[:, left] > hv[:, others].max(axis=1)
    is_low = lv[:, left] < lv[:, others].min(axis=1)
    hi = np.nonzero(is_high)[0] + left
    lo = np.nonzero(is_low)[0] + left
    return Swings(hi, h[hi], lo, l[lo], right)


def body_ratio(o: float, h: float, l: float, c: float) -> float:
    """|close-open| / (high-low); 0 for a zero-range candle."""
    rng = h - l
    return abs(c - o) / rng if rng > 0 else 0.0


def premium_discount_ratio(price: float, low: float, high: float) -> float:
    """Position of ``price`` in [low, high]: 0 = bottom (deep discount), 1 = top (deep
    premium), 0.5 = equilibrium. NaN for a degenerate range."""
    if high <= low:
        return float("nan")
    return (price - low) / (high - low)


def mirror_ohlc(o, h, l, c):
    """Price-mirror an OHLC series so short logic can reuse long logic."""
    o, h, l, c = (np.asarray(x, float) for x in (o, h, l, c))
    return -o, -l, -h, -c


def pips(price_distance: float, pip_size: float) -> float:
    return price_distance / pip_size
