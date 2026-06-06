"""Historical data loader with on-disk caching."""
from __future__ import annotations
import os
import sys
import warnings
from typing import Optional

import pandas as pd

warnings.filterwarnings("ignore")

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_cache")
CACHE_DIR = os.path.normpath(CACHE_DIR)


INSTRUMENTS = [
    # Crypto (24/7, big swings — good QML test)
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD",
    # FX majors
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X",
    # Indices / ETFs
    "^GSPC", "^NDX", "^FTSE", "SPY",
    # Commodities futures
    "GC=F", "SI=F", "CL=F", "NG=F",
    # US large caps
    "AAPL", "MSFT", "NVDA", "TSLA",
]


def _cache_path(symbol: str, interval: str, period: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = symbol.replace("=", "_eq_").replace("^", "idx_").replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe}__{interval}__{period}.parquet")


def fetch(
    symbol: str,
    interval: str = "1h",
    period: str = "720d",
    use_cache: bool = True,
) -> Optional[pd.DataFrame]:
    """Fetch OHLC for a symbol, caching to parquet."""
    cache = _cache_path(symbol, interval, period)
    if use_cache and os.path.exists(cache):
        try:
            return pd.read_parquet(cache)
        except Exception:
            pass
    import yfinance as yf
    try:
        df = yf.download(
            symbol, interval=interval, period=period,
            progress=False, auto_adjust=False, threads=False,
        )
    except Exception as e:
        print(f"  fetch error {symbol}: {e}", file=sys.stderr)
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    needed = ["Open", "High", "Low", "Close"]
    if not all(c in df.columns for c in needed):
        return None
    df = df[needed].dropna()
    df.index = pd.to_datetime(df.index)
    if use_cache:
        try:
            df.to_parquet(cache)
        except Exception:
            pass
    return df
