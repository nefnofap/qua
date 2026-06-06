"""QML strategy engine — single-pass bar-by-bar backtester.

Encodes the full QML / MPL framework:
    1. Pivot-based BOS / trend bias
    2. Sign of Weakness (rolling wick ratio) gate
    3. Final liquidity sweep
    4. QML level + frozen-at-sweep CHoCH neckline
    5. Order Block POI + FVG confluence
    6. Optional HTF EMA bias filter
    7. Min-RR filter to discard low-quality setups
    8. Configurable TP: external range liquidity OR fixed RR
    9. Optional partial TP at 1R + breakeven move
   10. Optional ATR trailing stop on the runner

Bars are processed left-to-right with no look-ahead. Limit fills require the
bar's intra-bar range to touch the entry; same-bar SL+TP touches resolve as
SL-first (conservative).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .config import Config
from .indicators import atr, find_pivots, htf_bias
from .mtf import htf_qml_bias
from .regime import realised_vol_pct, proxy_vol_pct, in_band
from .swings import major_swing_high, major_swing_low


# =============================================================================
# Trade dataclass
# =============================================================================
@dataclass
class Trade:
    symbol: str
    direction: int                   # +1 long, -1 short
    entry_time: pd.Timestamp
    entry_price: float
    sl: float                        # current (active) stop
    tp: float
    qty: float
    initial_risk: float              # |entry - original_sl| * qty (dollars)
    initial_sl: float                # immutable for R-multiple calc
    partial_taken: bool = False
    partial_pnl: float = 0.0
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    pnl: float = 0.0                 # total realised
    rr: float = 0.0                  # total pnl / initial_risk


# =============================================================================
# Internal state for an armed setup
# =============================================================================
@dataclass
class ArmedSetup:
    direction: int
    entry: float
    sl: float
    tp: float
    armed_bar: int
    sweep_extreme: float
    planned_rr: float


# =============================================================================
# Engine
# =============================================================================
class Engine:
    """Run the strategy against a single OHLC dataframe."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        # Snapshot of armed state at the end of the most recent run() — used
        # by the live signal generator. None when no setup is armed.
        self.last_armed_short: Optional["ArmedSetup"] = None
        self.last_armed_long: Optional["ArmedSetup"] = None
        self.last_bar_time: Optional[pd.Timestamp] = None

    # ----- helpers -----------------------------------------------------------
    def _sow_series(self, df: pd.DataFrame) -> pd.Series:
        bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
        upper = df["High"] - df[["Open", "Close"]].max(axis=1)
        lower = df[["Open", "Close"]].min(axis=1) - df["Low"]
        ratio = ((upper + lower) / bar_range).fillna(0).clip(0, 1)
        return ratio.rolling(self.cfg.sow_bars, min_periods=self.cfg.sow_bars).mean()

    @staticmethod
    def _overlap(a1: float, a2: float, b1: float, b2: float) -> bool:
        return min(a1, a2) <= max(b1, b2) and max(a1, a2) >= min(b1, b2)

    def _find_ob(
        self,
        i: int,
        direction: int,
        O: np.ndarray, H: np.ndarray, L: np.ndarray, C: np.ndarray,
    ) -> Optional[tuple[float, float, int]]:
        """Walk back to find the last opposite-coloured candle."""
        for k in range(1, self.cfg.ob_lookback + 1):
            j = i - k
            if j < 0:
                return None
            up = C[j] > O[j]
            dn = C[j] < O[j]
            if direction == -1 and up:        # short → bullish OB
                return float(H[j]), float(L[j]), j
            if direction == 1 and dn:         # long → bearish OB
                return float(H[j]), float(L[j]), j
        return None

    def _latest_fvg(
        self,
        i: int,
        direction: int,
        H: np.ndarray, L: np.ndarray, A: np.ndarray,
    ) -> Optional[tuple[float, float]]:
        """Most recent FVG within last 6 bars; returns (top, bot)."""
        for k in range(0, 6):
            idx = i - k
            if idx - 3 < 0:
                return None
            if direction == -1:               # bearish FVG: H[idx-1] < L[idx-3]
                if H[idx - 1] < L[idx - 3]:
                    size = L[idx - 3] - H[idx - 1]
                    if size >= (A[idx] if not np.isnan(A[idx]) else 0) * self.cfg.fvg_atr_mul:
                        return float(L[idx - 3]), float(H[idx - 1])
            else:                             # bullish FVG: L[idx-1] > H[idx-3]
                if L[idx - 1] > H[idx - 3]:
                    size = L[idx - 1] - H[idx - 3]
                    if size >= (A[idx] if not np.isnan(A[idx]) else 0) * self.cfg.fvg_atr_mul:
                        return float(L[idx - 1]), float(H[idx - 3])
        return None

    def _ext_liq_low(
        self,
        i: int,
        L: np.ndarray,
        swing_lo: list[tuple[int, float]] | None = None,
    ) -> Optional[float]:
        """Lowest low over the lookback window (external range liquidity)."""
        if self.cfg.use_major_swings_for_tp and swing_lo is not None:
            return major_swing_low(swing_lo, i, self.cfg.ext_liq_lookback, L)
        start = max(0, i - self.cfg.ext_liq_lookback)
        if start >= i:
            return None
        return float(np.min(L[start:i]))

    def _ext_liq_high(
        self,
        i: int,
        H: np.ndarray,
        swing_hi: list[tuple[int, float]] | None = None,
    ) -> Optional[float]:
        if self.cfg.use_major_swings_for_tp and swing_hi is not None:
            return major_swing_high(swing_hi, i, self.cfg.ext_liq_lookback, H)
        start = max(0, i - self.cfg.ext_liq_lookback)
        if start >= i:
            return None
        return float(np.max(H[start:i]))

    # ----- main loop ---------------------------------------------------------
    def run(self, df: pd.DataFrame, symbol: str) -> tuple[list[Trade], pd.Series]:
        cfg = self.cfg
        df = df.copy()
        df["ATR"] = atr(df, 14)
        df["SOW"] = self._sow_series(df)
        if cfg.use_htf:
            df["HTF_BIAS"] = htf_bias(df["Close"], cfg.htf_resample, cfg.htf_ema_len)
        else:
            df["HTF_BIAS"] = 0

        # v3: MTF stacked QML confluence
        if cfg.use_mtf_qml:
            df["MTF_QML"] = htf_qml_bias(
                df, cfg.mtf_resample, cfg.mtf_piv_left, cfg.mtf_piv_right,
            )
        else:
            df["MTF_QML"] = 0

        # v3: volatility regime mask
        if cfg.use_regime:
            if cfg.regime_proxy_symbol:
                # Caller must precompute proxy series and attach to df
                if "REGIME_PCT" not in df.columns:
                    df["REGIME_PCT"] = realised_vol_pct(
                        df["Close"], cfg.regime_window, cfg.regime_pct_lookback,
                    )
            else:
                df["REGIME_PCT"] = realised_vol_pct(
                    df["Close"], cfg.regime_window, cfg.regime_pct_lookback,
                )
            df["REGIME_OK"] = in_band(df["REGIME_PCT"], cfg.regime_lo, cfg.regime_hi)
        else:
            df["REGIME_OK"] = True
        ph, pl = find_pivots(df["High"], df["Low"], cfg.piv_left, cfg.piv_right)
        df["PH"] = ph
        df["PL"] = pl

        n = len(df)
        H = df["High"].values
        L = df["Low"].values
        O = df["Open"].values
        C = df["Close"].values
        A = df["ATR"].values
        SOW = df["SOW"].values
        BIAS = df["HTF_BIAS"].values
        MTF = df["MTF_QML"].values
        REG_OK = df["REGIME_OK"].values
        PHv = df["PH"].values
        PLv = df["PL"].values

        swing_hi: list[tuple[int, float]] = []   # newest first: (bar, price)
        swing_lo: list[tuple[int, float]] = []
        trend_bias = 0

        # frozen-at-sweep state
        qml_short_lvl = sweep_up_hi = neckline_short = None
        qml_short_x: Optional[int] = None
        qml_long_lvl = sweep_dn_lo = neckline_long = None
        qml_long_x: Optional[int] = None

        armed_short: Optional[ArmedSetup] = None
        armed_long: Optional[ArmedSetup] = None
        open_trade: Optional[Trade] = None
        trades: list[Trade] = []

        equity = cfg.initial_equity
        equity_curve = np.full(n, equity, dtype=float)
        fee = cfg.fee_bps / 1e4

        for i in range(n):
            # update swings
            if not math.isnan(PHv[i]):
                swing_hi.insert(0, (i - cfg.piv_right, float(PHv[i])))
                if len(swing_hi) > 16:
                    swing_hi.pop()
            if not math.isnan(PLv[i]):
                swing_lo.insert(0, (i - cfg.piv_right, float(PLv[i])))
                if len(swing_lo) > 16:
                    swing_lo.pop()

            last_hi = swing_hi[0][1] if swing_hi else None
            prev_hi = swing_hi[1][1] if len(swing_hi) > 1 else None
            prev_hi_x = swing_hi[1][0] if len(swing_hi) > 1 else None
            last_lo = swing_lo[0][1] if swing_lo else None
            prev_lo = swing_lo[1][1] if len(swing_lo) > 1 else None
            prev_lo_x = swing_lo[1][0] if len(swing_lo) > 1 else None

            # BOS
            if i > 0 and last_hi is not None and C[i] > last_hi and C[i - 1] <= last_hi:
                trend_bias = 1
            if i > 0 and last_lo is not None and C[i] < last_lo and C[i - 1] >= last_lo:
                trend_bias = -1

            sow_ok = (not cfg.use_sow) or (
                not np.isnan(SOW[i]) and SOW[i] >= cfg.sow_wick
            )

            # Sweep detection + freeze QML / neckline
            sweep_up = prev_hi is not None and H[i] > prev_hi and C[i] < prev_hi
            sweep_dn = prev_lo is not None and L[i] < prev_lo and C[i] > prev_lo

            if sweep_up and trend_bias == 1 and sow_ok and prev_hi_x is not None:
                sweep_up_hi = float(H[i])
                qml_short_lvl = float(prev_hi)
                qml_short_x = i
                seg_start = max(prev_hi_x, 0)
                neckline_short = float(L[seg_start : i + 1].min())

            if sweep_dn and trend_bias == -1 and sow_ok and prev_lo_x is not None:
                sweep_dn_lo = float(L[i])
                qml_long_lvl = float(prev_lo)
                qml_long_x = i
                seg_start = max(prev_lo_x, 0)
                neckline_long = float(H[seg_start : i + 1].max())

            # CHoCH (close beyond frozen neckline AFTER the sweep bar)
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

            # Arm short setup
            if armed_short is None and open_trade is None and choch_short \
                    and (not cfg.use_htf or BIAS[i] == -1) \
                    and (not cfg.use_mtf_qml or MTF[i] == -1) \
                    and (not cfg.use_regime or REG_OK[i]):
                ob = self._find_ob(i, -1, O, H, L, C)
                fvg_ok = True
                if cfg.use_fvg:
                    fvg = self._latest_fvg(i, -1, H, L, A)
                    fvg_ok = ob is not None and fvg is not None and \
                        self._overlap(fvg[0], fvg[1], ob[0], ob[1])
                if ob is not None and fvg_ok:
                    ob_hi, ob_lo, _ = ob
                    qml_px = qml_short_lvl
                    eq_px = (ob_hi + ob_lo) / 2
                    entry_px = qml_px if cfg.entry_mode == "QML" else eq_px
                    sl = sweep_up_hi + (A[i] if not np.isnan(A[i]) else 0) * cfg.sl_atr_mul
                    if cfg.tp_mode == "rr":
                        risk = sl - entry_px
                        tp = entry_px - cfg.tp_rr * risk if risk > 0 else None
                    else:
                        tp = self._ext_liq_low(i, L, swing_lo)
                    if entry_px is not None and tp is not None and sl > entry_px > tp:
                        risk = sl - entry_px
                        reward = entry_px - tp
                        planned_rr = reward / risk if risk > 0 else 0.0
                        if planned_rr >= cfg.min_rr:
                            armed_short = ArmedSetup(
                                -1, entry_px, sl, tp, i, sweep_up_hi, planned_rr
                            )
                            qml_short_lvl = sweep_up_hi = neckline_short = None
                            qml_short_x = None

            # Arm long setup
            if armed_long is None and open_trade is None and choch_long \
                    and (not cfg.use_htf or BIAS[i] == 1) \
                    and (not cfg.use_mtf_qml or MTF[i] == 1) \
                    and (not cfg.use_regime or REG_OK[i]):
                ob = self._find_ob(i, 1, O, H, L, C)
                fvg_ok = True
                if cfg.use_fvg:
                    fvg = self._latest_fvg(i, 1, H, L, A)
                    fvg_ok = ob is not None and fvg is not None and \
                        self._overlap(fvg[0], fvg[1], ob[0], ob[1])
                if ob is not None and fvg_ok:
                    ob_hi, ob_lo, _ = ob
                    qml_px = qml_long_lvl
                    eq_px = (ob_hi + ob_lo) / 2
                    entry_px = qml_px if cfg.entry_mode == "QML" else eq_px
                    sl = sweep_dn_lo - (A[i] if not np.isnan(A[i]) else 0) * cfg.sl_atr_mul
                    if cfg.tp_mode == "rr":
                        risk = entry_px - sl
                        tp = entry_px + cfg.tp_rr * risk if risk > 0 else None
                    else:
                        tp = self._ext_liq_high(i, H, swing_hi)
                    if entry_px is not None and tp is not None and sl < entry_px < tp:
                        risk = entry_px - sl
                        reward = tp - entry_px
                        planned_rr = reward / risk if risk > 0 else 0.0
                        if planned_rr >= cfg.min_rr:
                            armed_long = ArmedSetup(
                                1, entry_px, sl, tp, i, sweep_dn_lo, planned_rr
                            )
                            qml_long_lvl = sweep_dn_lo = neckline_long = None
                            qml_long_x = None

            # expire stale setups
            if armed_short and (i - armed_short.armed_bar) > cfg.zone_ttl:
                armed_short = None
            if armed_long and (i - armed_long.armed_bar) > cfg.zone_ttl:
                armed_long = None

            # ----- manage open trade -----
            if open_trade is not None:
                t = open_trade
                exit_px: Optional[float] = None
                reason = ""

                if t.direction == -1:
                    hit_sl = H[i] >= t.sl
                    hit_tp = L[i] <= t.tp
                    # Partial TP at +1R (or whatever cfg says)
                    if cfg.use_partial and not t.partial_taken:
                        partial_lvl = t.entry_price - cfg.partial_at_rr * (
                            t.initial_sl - t.entry_price
                        )
                        if L[i] <= partial_lvl:
                            partial_qty = t.qty * cfg.partial_frac
                            partial_gross = (
                                t.entry_price - partial_lvl
                            ) * partial_qty
                            cost = (t.entry_price + partial_lvl) * partial_qty * fee
                            t.partial_pnl = partial_gross - cost
                            equity += t.partial_pnl
                            t.qty = t.qty - partial_qty
                            t.partial_taken = True
                            if cfg.move_be_at_partial:
                                t.sl = min(t.sl, t.entry_price)
                    # Trailing stop on the runner
                    if cfg.use_trail and t.partial_taken and not np.isnan(A[i]):
                        new_sl = C[i] + cfg.trail_atr_mul * A[i]
                        t.sl = min(t.sl, new_sl)

                    hit_sl = H[i] >= t.sl
                    hit_tp = L[i] <= t.tp
                    if hit_sl and hit_tp:
                        exit_px, reason = t.sl, "SL"
                    elif hit_sl:
                        exit_px, reason = t.sl, "SL"
                    elif hit_tp:
                        exit_px, reason = t.tp, "TP"

                else:  # long
                    if cfg.use_partial and not t.partial_taken:
                        partial_lvl = t.entry_price + cfg.partial_at_rr * (
                            t.entry_price - t.initial_sl
                        )
                        if H[i] >= partial_lvl:
                            partial_qty = t.qty * cfg.partial_frac
                            partial_gross = (
                                partial_lvl - t.entry_price
                            ) * partial_qty
                            cost = (t.entry_price + partial_lvl) * partial_qty * fee
                            t.partial_pnl = partial_gross - cost
                            equity += t.partial_pnl
                            t.qty = t.qty - partial_qty
                            t.partial_taken = True
                            if cfg.move_be_at_partial:
                                t.sl = max(t.sl, t.entry_price)
                    if cfg.use_trail and t.partial_taken and not np.isnan(A[i]):
                        new_sl = C[i] - cfg.trail_atr_mul * A[i]
                        t.sl = max(t.sl, new_sl)

                    hit_sl = L[i] <= t.sl
                    hit_tp = H[i] >= t.tp
                    if hit_sl and hit_tp:
                        exit_px, reason = t.sl, "SL"
                    elif hit_sl:
                        exit_px, reason = t.sl, "SL"
                    elif hit_tp:
                        exit_px, reason = t.tp, "TP"

                if exit_px is not None:
                    gross = (exit_px - t.entry_price) * t.direction * t.qty
                    cost = (t.entry_price + exit_px) * t.qty * fee
                    final_leg = gross - cost
                    total_pnl = t.partial_pnl + final_leg
                    t.exit_time = df.index[i]
                    t.exit_price = exit_px
                    t.exit_reason = reason
                    t.pnl = total_pnl
                    t.rr = total_pnl / max(t.initial_risk, 1e-9)
                    equity += final_leg
                    trades.append(t)
                    open_trade = None

            # ----- fill armed setups -----
            if open_trade is None and armed_short is not None:
                if H[i] >= armed_short.entry and H[i] < armed_short.sl:
                    risk = armed_short.sl - armed_short.entry
                    qty = (equity * cfg.risk_per_trade) / max(risk, 1e-9)
                    open_trade = Trade(
                        symbol=symbol,
                        direction=-1,
                        entry_time=df.index[i],
                        entry_price=armed_short.entry,
                        sl=armed_short.sl,
                        tp=armed_short.tp,
                        qty=qty,
                        initial_risk=risk * qty,
                        initial_sl=armed_short.sl,
                    )
                    armed_short = None
                elif H[i] >= armed_short.entry:
                    armed_short = None  # invalidated, would stop out same bar

            if open_trade is None and armed_long is not None:
                if L[i] <= armed_long.entry and L[i] > armed_long.sl:
                    risk = armed_long.entry - armed_long.sl
                    qty = (equity * cfg.risk_per_trade) / max(risk, 1e-9)
                    open_trade = Trade(
                        symbol=symbol,
                        direction=1,
                        entry_time=df.index[i],
                        entry_price=armed_long.entry,
                        sl=armed_long.sl,
                        tp=armed_long.tp,
                        qty=qty,
                        initial_risk=risk * qty,
                        initial_sl=armed_long.sl,
                    )
                    armed_long = None
                elif L[i] <= armed_long.entry:
                    armed_long = None

            equity_curve[i] = equity

        # Snapshot final armed state for live signal consumers.
        self.last_armed_short = armed_short
        self.last_armed_long = armed_long
        self.last_bar_time = df.index[-1] if len(df) else None

        return trades, pd.Series(equity_curve, index=df.index, name="equity")
