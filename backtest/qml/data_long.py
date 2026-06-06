"""Long-history daily data loader for the 2020-2025 backtest window.

Separate from `data.py` (which is yfinance 720d/1h-only) so we can use
daily bars going back further. Cached as parquet next to the 1h cache.
"""
from __future__ import annotations
import os
import sys
import warnings
from typing import Optional

import pandas as pd

warnings.filterwarnings("ignore")

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_cache")
CACHE_DIR = os.path.normpath(CACHE_DIR)


def _safe(symbol: str) -> str:
    return symbol.replace("=", "_eq_").replace("^", "idx_").replace("/", "_")


def fetch_long(
    symbol: str,
    start: str = "2019-12-01",
    end: str = "2026-01-01",
    interval: str = "1d",
    use_cache: bool = True,
) -> Optional[pd.DataFrame]:
    """Fetch long-history bars; cache to parquet."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(
        CACHE_DIR,
        f"{_safe(symbol)}__{interval}__{start}__{end}.parquet",
    )
    if use_cache and os.path.exists(cache):
        try:
            return pd.read_parquet(cache)
        except Exception:
            pass

    import yfinance as yf
    try:
        df = yf.download(
            symbol, start=start, end=end, interval=interval,
            progress=False, auto_adjust=False, threads=False,
        )
    except Exception as e:
        print(f"  fetch_long error {symbol}: {e}", file=sys.stderr)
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
    if df.index.tz is not None:
        df = df.tz_localize(None)
    if use_cache:
        try:
            df.to_parquet(cache)
        except Exception:
            pass
    return df
