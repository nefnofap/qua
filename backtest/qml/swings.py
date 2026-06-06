"""Swing-of-swings detection for external-range-liquidity TPs.

The naive ext-liq proxy uses `min(L)` / `max(H)` over a fixed lookback. That
hits *any* prior wick, including liquidity-sweep tails. A swing-of-swings
extreme requires the level to itself be a confirmed pivot (so it survived
`piv_right` bars of follow-through), giving a more meaningful structural
target.

Both helpers walk back the most-recent confirmed pivots of the requested
direction and pick the deepest one within the lookback. If no qualifying
pivot is found they fall back to the simple lookback extreme so callers
never see `None`.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd


def major_swing_low(
    swing_lo: list[tuple[int, float]],
    current_bar: int,
    lookback: int,
    L_arr: np.ndarray,
) -> Optional[float]:
    """Return the lowest CONFIRMED pivot low inside the lookback window.

    swing_lo is the engine's running list, newest-first: [(bar_idx, price), ...].
    """
    if not len(L_arr):
        return None
    cutoff = current_bar - lookback
    candidates = [p for (b, p) in swing_lo if b >= cutoff]
    if candidates:
        return float(min(candidates))
    # fallback: simple lowest-low over lookback
    start = max(0, current_bar - lookback)
    if start >= current_bar:
        return None
    return float(np.min(L_arr[start:current_bar]))


def major_swing_high(
    swing_hi: list[tuple[int, float]],
    current_bar: int,
    lookback: int,
    H_arr: np.ndarray,
) -> Optional[float]:
    """Return the highest CONFIRMED pivot high inside the lookback window."""
    if not len(H_arr):
        return None
    cutoff = current_bar - lookback
    candidates = [p for (b, p) in swing_hi if b >= cutoff]
    if candidates:
        return float(max(candidates))
    start = max(0, current_bar - lookback)
    if start >= current_bar:
        return None
    return float(np.max(H_arr[start:current_bar]))
