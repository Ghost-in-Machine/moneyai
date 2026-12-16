"""Shared builders for tests (no fixtures needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ict_bot.config import Config
from ict_bot.signals import SetupParams

# A deliberately LOOSE configuration so that synthetic data produces trades. Not a recommendation.
LOOSE = {
    "bias": {"agreement": "any", "swing_left": 1, "swing_right": 1},
    "sessions": {"enabled": False},
    "setup": {"swing_left": 1, "swing_right": 1,
              "sweep": {"min_sweep_pips": 0.2, "max_age_bars": 30},
              "mss": {"min_body_ratio": 0.2, "max_bars_after_sweep": 15},
              "fvg": {"min_gap_pips": 0.2, "max_bars_after_mss": 6},
              "dealing_range": {"enabled": False}},
    "trigger": {"close_beyond_fvg_mid": False, "min_body_ratio": 0.2},
    "risk": {"max_stop_pips": 60, "max_daily_loss": 0.2,
             "kill_switch": {"max_drawdown": 0.5, "max_consecutive_losses": 50}},
}


def deep_update(base: dict, upd: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in upd.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def loose_cfg(**overrides) -> Config:
    return Config.from_dict(deep_update(LOOSE, overrides))


# Hand-made long setup (pip_size = 1.0 in SetupParams below): swing low 90 (bar 6) is swept at
# bar 11, bar 12 is a displacement candle closing above the lower high 100 (MSS), and bar 13
# leaves a bullish FVG [95, 100].
LONG_BARS = [
    (100, 102, 99, 101), (101, 103, 100, 102), (102, 110, 101, 108), (108, 109, 104, 105),
    (105, 106, 100, 101), (101, 102, 96, 97), (97, 98, 90, 92), (92, 96, 91, 95),
    (95, 99, 92, 98), (98, 100, 94, 96), (96, 97, 93, 94), (94, 95, 88, 94.5),
    (94.5, 104, 94, 103.5), (103.5, 108, 100, 107), (107, 109, 103, 104), (104, 105, 101, 102),
]
P = SetupParams(pip_size=1.0, swing_left=2, swing_right=2, mss_min_body_ratio=0.5,
                dr_max_discount_ratio=0.5)


def arrays(bars):
    a = np.array(bars, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def mirror_bars(bars, k=200.0):
    return [(k - o, k - l, k - h, k - c) for o, h, l, c in bars]


def frame_df(n_days: int = 3, seed: int = 1) -> pd.DataFrame:
    from ict_bot.market_data import generate_synthetic_candles
    return generate_synthetic_candles(days=n_days, seed=seed)
