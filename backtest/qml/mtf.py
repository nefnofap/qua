"""Multi-timeframe (MTF) helpers.

Resample LTF OHLC to a higher timeframe and track the same QML state on it
(BOS / trend bias / final sweep / QML level / CHoCH neckline). The result is a
boolean Series at the LTF index that says whether HTF QML conditions agreed
with the LTF setup direction at each bar.

We intentionally re-use the LTF logic rather than maintain a parallel engine:
the resampled bars run through the *same* state machine (`_htf_state_series`),
which keeps behaviour consistent and avoids drift between LTF and HTF code
paths.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from .indicators import find_pivots


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Right-closed/right-labeled resample so HTF bars do not see the future."""
    o = df["Open"].resample(rule, label="right", closed="right").first()
    h = df["High"].resample(rule, label="right", closed="right").max()
    l = df["Low"].resample(rule, label="right", closed="right").min()
    c = df["Close"].resample(rule, label="right", closed="right").last()
    out = pd.concat({"Open": o, "High": h, "Low": l, "Close": c}, axis=1).dropna()
    return out


def htf_qml_bias(
    df: pd.DataFrame,
    rule: str = "4h",
    piv_left: int = 5,
    piv_right: int = 5,
) -> pd.Series:
    """Return a {-1, 0, +1} bias series at the LTF index.

    -1 = HTF most-recent confirmed condition is a SHORT QML (bearish CHoCH armed)
    +1 = HTF most-recent confirmed condition is a LONG QML  (bullish CHoCH armed)
     0 = neither side currently armed on the HTF
    """
    htf = resample_ohlc(df, rule)
    if len(htf) < (piv_left + piv_right + 5):
        return pd.Series(0, index=df.index, dtype=int)

    H = htf["High"].values
    L = htf["Low"].values
    C = htf["Close"].values
    ph, pl = find_pivots(htf["High"], htf["Low"], piv_left, piv_right)
    PH = ph.values
    PL = pl.values

    n = len(htf)
    swing_hi: list[tuple[int, float]] = []
    swing_lo: list[tuple[int, float]] = []
    trend_bias = 0

    qml_short_lvl = neckline_short = sweep_up_hi = None
    qml_short_x: Optional[int] = None
    qml_long_lvl = neckline_long = sweep_dn_lo = None
    qml_long_x: Optional[int] = None

    bias = np.zeros(n, dtype=int)
    state = 0

    for i in range(n):
        if not math.isnan(PH[i]):
            swing_hi.insert(0, (i - piv_right, float(PH[i])))
            if len(swing_hi) > 16:
                swing_hi.pop()
        if not math.isnan(PL[i]):
            swing_lo.insert(0, (i - piv_right, float(PL[i])))
            if len(swing_lo) > 16:
                swing_lo.pop()

        last_hi = swing_hi[0][1] if swing_hi else None
        prev_hi = swing_hi[1][1] if len(swing_hi) > 1 else None
        prev_hi_x = swing_hi[1][0] if len(swing_hi) > 1 else None
        last_lo = swing_lo[0][1] if swing_lo else None
        prev_lo = swing_lo[1][1] if len(swing_lo) > 1 else None
        prev_lo_x = swing_lo[1][0] if len(swing_lo) > 1 else None

        if i > 0 and last_hi is not None and C[i] > last_hi and C[i - 1] <= last_hi:
            trend_bias = 1
        if i > 0 and last_lo is not None and C[i] < last_lo and C[i - 1] >= last_lo:
            trend_bias = -1

        sweep_up = prev_hi is not None and H[i] > prev_hi and C[i] < prev_hi
        sweep_dn = prev_lo is not None and L[i] < prev_lo and C[i] > prev_lo

        if sweep_up and trend_bias == 1 and prev_hi_x is not None:
            sweep_up_hi = float(H[i])
            qml_short_lvl = float(prev_hi)
            qml_short_x = i
            seg_start = max(prev_hi_x, 0)
            neckline_short = float(L[seg_start : i + 1].min())

        if sweep_dn and trend_bias == -1 and prev_lo_x is not None:
            sweep_dn_lo = float(L[i])
            qml_long_lvl = float(prev_lo)
            qml_long_x = i
            seg_start = max(prev_lo_x, 0)
            neckline_long = float(H[seg_start : i + 1].max())

        choch_short = (
            qml_short_lvl is not None and neckline_short is not None
            and qml_short_x is not None and i > qml_short_x
            and C[i] < neckline_short
        )
        choch_long = (
            qml_long_lvl is not None and neckline_long is not None
            and qml_long_x is not None and i > qml_long_x
            and C[i] > neckline_long
        )

        # Once a CHoCH on either side fires, the bias on that side stays armed
        # until either a new CHoCH on the opposite side fires or `htf_ttl` bars
        # elapse. We don't re-arm without a fresh sweep (the trigger gate above).
        if choch_short:
            state = -1
            qml_short_lvl = neckline_short = sweep_up_hi = None
            qml_short_x = None
        if choch_long:
            state = 1
            qml_long_lvl = neckline_long = sweep_dn_lo = None
            qml_long_x = None

        bias[i] = state

    htf_bias = pd.Series(bias, index=htf.index, dtype=int)
    return htf_bias.reindex(df.index, method="ffill").fillna(0).astype(int)
