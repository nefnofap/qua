"""Volatility regime helpers.

Two complementary signals:
  - realised_vol_pct: rolling realised volatility percentile of the symbol
    itself (computed from log returns of `Close`).
  - vix_pct: rolling percentile of an external proxy series (e.g. ^VIX) when
    available. Falls back to the symbol's own realised vol when not provided.

Both return a Series in [0, 1] aligned to the input index.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def realised_vol_pct(
    close: pd.Series,
    window: int = 20,
    pct_lookback: int = 500,
) -> pd.Series:
    """Rolling realised volatility, expressed as a rolling percentile.

    Args:
        close: price series.
        window: bars in the realised-vol window.
        pct_lookback: bars to compute the percentile rank over.
    """
    log_ret = np.log(close).diff()
    rv = log_ret.rolling(window, min_periods=window).std()
    pct = rv.rolling(pct_lookback, min_periods=window * 2).rank(pct=True)
    return pct.fillna(0.5)


def proxy_vol_pct(
    proxy_close: pd.Series,
    target_index: pd.Index,
    pct_lookback: int = 500,
) -> pd.Series:
    """Percentile rank of an external vol proxy (e.g. ^VIX), reindexed to target."""
    pct = proxy_close.rolling(pct_lookback, min_periods=20).rank(pct=True)
    return pct.reindex(target_index, method="ffill").fillna(0.5)


def in_band(pct: pd.Series, lo: float, hi: float) -> pd.Series:
    """Boolean mask: True when pct is in the [lo, hi] band (inclusive)."""
    return (pct >= lo) & (pct <= hi)
