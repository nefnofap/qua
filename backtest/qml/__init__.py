"""QML strategy research package."""
from .config import Config
from .engine import Engine, Trade
from .data import fetch, INSTRUMENTS
from .metrics import summarize, equity_curve_from_trades
from .mtf import htf_qml_bias, resample_ohlc
from .regime import realised_vol_pct, proxy_vol_pct, in_band
from .swings import major_swing_high, major_swing_low

__all__ = [
    "Config",
    "Engine",
    "Trade",
    "fetch",
    "INSTRUMENTS",
    "summarize",
    "equity_curve_from_trades",
    "htf_qml_bias",
    "resample_ohlc",
    "realised_vol_pct",
    "proxy_vol_pct",
    "in_band",
    "major_swing_high",
    "major_swing_low",
]
