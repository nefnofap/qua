"""Diagnostic harness — run the QML logic on one symbol and count
how many bars survive each gate.
"""
from __future__ import annotations
import math
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from backtest.qml_backtest import Config, atr, find_pivots, fetch  # noqa: E402


def diagnose(df: pd.DataFrame, cfg: Config, symbol: str) -> dict:
    df = df.copy()
    df["ATR"] = atr(df, 14)
    ph, pl = find_pivots(df["High"], df["Low"], cfg.piv_left, cfg.piv_right)
    df["PH"] = ph
    df["PL"] = pl

    bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
    upper = df["High"] - df[["Open", "Close"]].max(axis=1)
    lower = df[["Open", "Close"]].min(axis=1) - df["Low"]
    wick_ratio = ((upper + lower) / bar_range).fillna(0).clip(0, 1)
    df["SOW"] = wick_ratio.rolling(cfg.sow_bars, min_periods=cfg.sow_bars).mean()

    n = len(df)
    H = df["High"].values
    L = df["Low"].values
    O = df["Open"].values
    C = df["Close"].values
    A = df["ATR"].values

    swing_hi = []
    swing_lo = []
    trend_bias = 0
    qml_short_lvl = qml_short_x = sweep_up_hi = neckline_short_fixed = None
    qml_long_lvl = qml_long_x = sweep_dn_lo = neckline_long_fixed = None

    cnt = dict(
        bars=n, ph_count=0, pl_count=0,
        bos_up=0, bos_dn=0,
        sweep_up=0, sweep_dn=0,
        sweep_up_in_uptrend=0, sweep_dn_in_downtrend=0,
        sweep_up_with_sow=0, sweep_dn_with_sow=0,
        choch_short=0, choch_long=0,
        ob_found_short=0, ob_found_long=0,
        fvg_match_short=0, fvg_match_long=0,
        valid_sl_tp_short=0, valid_sl_tp_long=0,
        trend_bias_up_bars=0, trend_bias_dn_bars=0,
    )

    for i in range(n):
        if not math.isnan(df["PH"].iat[i]):
            swing_hi.insert(0, (i - cfg.piv_right, float(df["PH"].iat[i])))
            cnt["ph_count"] += 1
            if len(swing_hi) > 12:
                swing_hi.pop()
        if not math.isnan(df["PL"].iat[i]):
            swing_lo.insert(0, (i - cfg.piv_right, float(df["PL"].iat[i])))
            cnt["pl_count"] += 1
            if len(swing_lo) > 12:
                swing_lo.pop()

        last_hi = swing_hi[0][1] if swing_hi else None
        prev_hi = swing_hi[1][1] if len(swing_hi) > 1 else None
        last_lo = swing_lo[0][1] if swing_lo else None
        prev_lo = swing_lo[1][1] if len(swing_lo) > 1 else None

        if i > 0 and last_hi is not None and C[i] > last_hi and C[i - 1] <= last_hi:
            trend_bias = 1
            cnt["bos_up"] += 1
        if i > 0 and last_lo is not None and C[i] < last_lo and C[i - 1] >= last_lo:
            trend_bias = -1
            cnt["bos_dn"] += 1

        if trend_bias == 1:
            cnt["trend_bias_up_bars"] += 1
        elif trend_bias == -1:
            cnt["trend_bias_dn_bars"] += 1

        sow_val = df["SOW"].iat[i]
        sow_ok = (not cfg.use_sow) or (not np.isnan(sow_val) and sow_val >= cfg.sow_wick)

        sweep_up = prev_hi is not None and H[i] > prev_hi and C[i] < prev_hi
        sweep_dn = prev_lo is not None and L[i] < prev_lo and C[i] > prev_lo
        if sweep_up:
            cnt["sweep_up"] += 1
            if trend_bias == 1:
                cnt["sweep_up_in_uptrend"] += 1
                if sow_ok:
                    cnt["sweep_up_with_sow"] += 1
                    sweep_up_hi = float(H[i])
                    qml_short_lvl = float(prev_hi)
                    qml_short_x = i
                    qml_pivot_x = swing_hi[1][0] if len(swing_hi) > 1 else max(0, i - 1)
                    neckline_short_fixed = float(L[max(qml_pivot_x, 0) : i + 1].min())
        if sweep_dn:
            cnt["sweep_dn"] += 1
            if trend_bias == -1:
                cnt["sweep_dn_in_downtrend"] += 1
                if sow_ok:
                    cnt["sweep_dn_with_sow"] += 1
                    sweep_dn_lo = float(L[i])
                    qml_long_lvl = float(prev_lo)
                    qml_long_x = i
                    qml_pivot_x = swing_lo[1][0] if len(swing_lo) > 1 else max(0, i - 1)
                    neckline_long_fixed = float(H[max(qml_pivot_x, 0) : i + 1].max())

        choch_short = (
            qml_short_lvl is not None
            and neckline_short_fixed is not None
            and i > qml_short_x
            and C[i] < neckline_short_fixed
        )
        choch_long = (
            qml_long_lvl is not None
            and neckline_long_fixed is not None
            and i > qml_long_x
            and C[i] > neckline_long_fixed
        )

        if choch_short:
            cnt["choch_short"] += 1
            # OB
            ob = None
            for k in range(1, cfg.ob_lookback + 1):
                j = i - k
                if j < 0:
                    break
                if C[j] > O[j]:
                    ob = (float(H[j]), float(L[j]), j)
                    break
            if ob is not None:
                cnt["ob_found_short"] += 1
                # FVG
                fvg_ok = True
                if cfg.use_fvg:
                    fvg_ok = False
                    for k in range(0, 6):
                        idx = i - k
                        if idx - 3 < 0:
                            break
                        if H[idx - 1] < L[idx - 3]:
                            size = L[idx - 3] - H[idx - 1]
                            if size >= (A[idx] if not np.isnan(A[idx]) else 0) * cfg.fvg_atr_mul:
                                top, bot = float(L[idx - 3]), float(H[idx - 1])
                                if min(top, bot) <= max(ob[0], ob[1]) and \
                                   max(top, bot) >= min(ob[0], ob[1]):
                                    fvg_ok = True
                                    break
                if fvg_ok:
                    cnt["fvg_match_short"] += 1
                    sl = sweep_up_hi + (A[i] if not np.isnan(A[i]) else 0) * cfg.sl_atr_mul
                    qml_px = qml_short_lvl
                    eq_px = (ob[0] + ob[1]) / 2
                    entry_px = qml_px if cfg.entry_mode == "QML" else eq_px
                    tp = swing_lo[min(len(swing_lo) - 1, 3)][1] if len(swing_lo) >= 2 else None
                    if tp is not None and sl > entry_px > tp:
                        cnt["valid_sl_tp_short"] += 1

            # reset to avoid re-counting
            qml_short_lvl = qml_short_x = sweep_up_hi = neckline_short_fixed = None

        if choch_long:
            cnt["choch_long"] += 1
            ob = None
            for k in range(1, cfg.ob_lookback + 1):
                j = i - k
                if j < 0:
                    break
                if C[j] < O[j]:
                    ob = (float(H[j]), float(L[j]), j)
                    break
            if ob is not None:
                cnt["ob_found_long"] += 1
                fvg_ok = True
                if cfg.use_fvg:
                    fvg_ok = False
                    for k in range(0, 6):
                        idx = i - k
                        if idx - 3 < 0:
                            break
                        if L[idx - 1] > H[idx - 3]:
                            size = L[idx - 1] - H[idx - 3]
                            if size >= (A[idx] if not np.isnan(A[idx]) else 0) * cfg.fvg_atr_mul:
                                top, bot = float(L[idx - 1]), float(H[idx - 3])
                                if min(top, bot) <= max(ob[0], ob[1]) and \
                                   max(top, bot) >= min(ob[0], ob[1]):
                                    fvg_ok = True
                                    break
                if fvg_ok:
                    cnt["fvg_match_long"] += 1
                    sl = sweep_dn_lo - (A[i] if not np.isnan(A[i]) else 0) * cfg.sl_atr_mul
                    qml_px = qml_long_lvl
                    eq_px = (ob[0] + ob[1]) / 2
                    entry_px = qml_px if cfg.entry_mode == "QML" else eq_px
                    tp = swing_hi[min(len(swing_hi) - 1, 3)][1] if len(swing_hi) >= 2 else None
                    if tp is not None and sl < entry_px < tp:
                        cnt["valid_sl_tp_long"] += 1

            qml_long_lvl = qml_long_x = sweep_dn_lo = neckline_long_fixed = None

    return cnt


if __name__ == "__main__":
    cfg = Config()
    for sym in ["BTC-USD", "EURUSD=X", "AAPL", "GC=F"]:
        df = fetch(sym, interval="1h", period="720d")
        if df is None:
            print(f"{sym}: no data")
            continue
        cnt = diagnose(df, cfg, sym)
        print(f"\n=== {sym} ===")
        for k, v in cnt.items():
            print(f"  {k:<28} {v}")
