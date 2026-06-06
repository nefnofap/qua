"""Technical indicator helpers used by the QML engine."""
from __future__ import annotations
import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat(
        [(h - l).abs(), (h - pc).abs(), (l - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def find_pivots(
    series_h: pd.Series,
    series_l: pd.Series,
    left: int,
    right: int,
):
    """Confirmed pivots; the value lands `right` bars *after* the pivot bar.

    Returns (pivot_high, pivot_low) Series aligned to confirmation bars.
    """
    n = len(series_h)
    ph = pd.Series(np.nan, index=series_h.index)
    pl = pd.Series(np.nan, index=series_l.index)
    h = series_h.values
    l = series_l.values
    for i in range(left, n - right):
        seg_h = h[i - left : i + right + 1]
        seg_l = l[i - left : i + right + 1]
        if h[i] == seg_h.max() and (seg_h == h[i]).sum() == 1:
            ph.iloc[i + right] = h[i]
        if l[i] == seg_l.min() and (seg_l == l[i]).sum() == 1:
            pl.iloc[i + right] = l[i]
    return ph, pl


def htf_bias(close: pd.Series, resample: str = "1D", ema_len: int = 50) -> pd.Series:
    """Return +1/-1 bias series aligned to the input index."""
    daily = close.resample(resample).last().dropna()
    ema = daily.ewm(span=ema_len, adjust=False).mean()
    bias = np.where(daily > ema, 1, -1)
    return pd.Series(bias, index=daily.index).reindex(close.index, method="ffill").fillna(0)
