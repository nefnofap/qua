"""
QML / MPL Institutional Strategy — Python backtest port.

Mirrors the logic of qml_strategy.pine bar-by-bar:
  - Pivot-based BOS / trend bias
  - Sign of Weakness (rolling wick ratio)
  - Final liquidity sweep
  - QML level + CHoCH neckline break
  - Order Block POI + FVG confluence
  - Entry: QML limit OR 50% OB equilibrium (MPL)
  - SL beyond sweep extreme + ATR buffer
  - TP at external range liquidity (older opposite swing)
  - Break-even move at configurable RR
  - Zone TTL (auto-cancel stale limits)

Runs over 20 instruments via yfinance, then prints a per-instrument
leaderboard plus an aggregate summary.
"""
from __future__ import annotations

import math
import sys
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# =============================================================================
# CONFIG
# =============================================================================
@dataclass
class Config:
    # Structure
    piv_left: int = 5
    piv_right: int = 5
    # SoW
    use_sow: bool = True
    sow_bars: int = 5
    sow_wick: float = 0.55
    # FVG
    use_fvg: bool = True
    fvg_atr_mul: float = 0.10
    # Entry / risk
    entry_mode: str = "QML"          # "QML" | "EQ"
    sl_atr_mul: float = 0.25
    be_rr: float = 1.0
    zone_ttl: int = 80
    ob_lookback: int = 30
    # HTF filter (off by default; daily EMA50 of close)
    use_htf: bool = False
    htf_ema_len: int = 50
    # Sizing
    risk_per_trade: float = 0.01     # 1% equity at risk per trade
    initial_equity: float = 10_000.0
    # Costs (one-way fee + slippage in price fraction)
    fee_bps: float = 2.0             # 2 bps per side


# =============================================================================
# INDICATORS
# =============================================================================
def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def find_pivots(series_h: pd.Series, series_l: pd.Series, left: int, right: int):
    """Return (pivot_high_value_at_confirmation_bar, pivot_low_...)."""
    n = len(series_h)
    ph = pd.Series(np.nan, index=series_h.index)
    pl = pd.Series(np.nan, index=series_l.index)
    h = series_h.values
    l = series_l.values
    for i in range(left, n - right):
        seg_h = h[i - left : i + right + 1]
        seg_l = l[i - left : i + right + 1]
        if h[i] == seg_h.max() and (seg_h == h[i]).sum() == 1:
            # Confirmed `right` bars later
            ph.iloc[i + right] = h[i]
        if l[i] == seg_l.min() and (seg_l == l[i]).sum() == 1:
            pl.iloc[i + right] = l[i]
    return ph, pl


# =============================================================================
# BACKTEST CORE
# =============================================================================
@dataclass
class Trade:
    symbol: str
    direction: int                 # +1 long, -1 short
    entry_time: pd.Timestamp
    entry_price: float
    sl: float
    tp: float
    qty: float
    initial_risk: float = 0.0      # |entry - original_sl| * qty
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    pnl: float = 0.0
    rr: float = 0.0


@dataclass
class ArmedSetup:
    direction: int
    entry: float
    sl: float
    tp: float
    armed_bar: int
    sweep_extreme: float


def run_symbol(df: pd.DataFrame, symbol: str, cfg: Config) -> tuple[list[Trade], pd.Series]:
    df = df.copy()
    df["ATR"] = atr(df, 14)

    # HTF EMA bias (resampled daily)
    if cfg.use_htf:
        daily = df["Close"].resample("1D").last().dropna()
        ema = daily.ewm(span=cfg.htf_ema_len, adjust=False).mean()
        bias = np.where(daily > ema, 1, -1)
        bias_s = pd.Series(bias, index=daily.index).reindex(df.index, method="ffill")
        df["HTF_BIAS"] = bias_s
    else:
        df["HTF_BIAS"] = 0

    ph, pl = find_pivots(df["High"], df["Low"], cfg.piv_left, cfg.piv_right)
    df["PH"] = ph
    df["PL"] = pl

    # Wick ratio + rolling SoW
    bar_range = (df["High"] - df["Low"]).replace(0, np.nan)
    upper = df["High"] - df[["Open", "Close"]].max(axis=1)
    lower = df[["Open", "Close"]].min(axis=1) - df["Low"]
    wick_ratio = ((upper + lower) / bar_range).fillna(0).clip(0, 1)
    df["SOW"] = wick_ratio.rolling(cfg.sow_bars, min_periods=cfg.sow_bars).mean()

    # FVGs (3-bar): bearish if H[i-1] < L[i-3]; bullish if L[i-1] > H[i-3]
    H = df["High"].values
    L = df["Low"].values
    O = df["Open"].values
    C = df["Close"].values
    A = df["ATR"].values

    n = len(df)
    swing_hi: list[tuple[int, float]] = []   # (bar_index, price), newest first
    swing_lo: list[tuple[int, float]] = []

    armed_short: Optional[ArmedSetup] = None
    armed_long: Optional[ArmedSetup] = None

    open_trade: Optional[Trade] = None
    trades: list[Trade] = []

    equity = cfg.initial_equity
    equity_curve = np.full(n, equity, dtype=float)

    trend_bias = 0
    fee = cfg.fee_bps / 1e4

    # State for QML capture (frozen at the sweep bar)
    qml_short_lvl = qml_short_x = None
    sweep_up_hi = None
    neckline_short_fixed: Optional[float] = None
    qml_long_lvl = qml_long_x = None
    sweep_dn_lo = None
    neckline_long_fixed: Optional[float] = None

    for i in range(n):
        # Update swings on bar i if a pivot was confirmed at i
        if not math.isnan(df["PH"].iat[i]):
            # The pivot itself sat at i - piv_right; price is df["PH"].iat[i]
            piv_x = i - cfg.piv_right
            piv_p = float(df["PH"].iat[i])
            swing_hi.insert(0, (piv_x, piv_p))
            if len(swing_hi) > 12:
                swing_hi.pop()
        if not math.isnan(df["PL"].iat[i]):
            piv_x = i - cfg.piv_right
            piv_p = float(df["PL"].iat[i])
            swing_lo.insert(0, (piv_x, piv_p))
            if len(swing_lo) > 12:
                swing_lo.pop()

        last_hi = swing_hi[0][1] if swing_hi else None
        prev_hi = swing_hi[1][1] if len(swing_hi) > 1 else None
        last_lo = swing_lo[0][1] if swing_lo else None
        prev_lo = swing_lo[1][1] if len(swing_lo) > 1 else None

        # BOS detection on this bar's close
        if i > 0 and last_hi is not None and C[i] > last_hi and C[i - 1] <= last_hi:
            trend_bias = 1
        if i > 0 and last_lo is not None and C[i] < last_lo and C[i - 1] >= last_lo:
            trend_bias = -1

        # SoW gate
        sow_val = df["SOW"].iat[i]
        sow_ok = (not cfg.use_sow) or (not np.isnan(sow_val) and sow_val >= cfg.sow_wick)

        # HTF gate
        htf_b = df["HTF_BIAS"].iat[i] if cfg.use_htf else 0

        # Sweep detection
        sweep_up = (
            prev_hi is not None
            and H[i] > prev_hi
            and C[i] < prev_hi
        )
        sweep_dn = (
            prev_lo is not None
            and L[i] < prev_lo
            and C[i] > prev_lo
        )

        if sweep_up and trend_bias == 1 and sow_ok:
            sweep_up_hi = float(H[i])
            qml_short_lvl = float(prev_hi)
            qml_short_x = i
            # Freeze neckline as lowest low between QML pivot bar and sweep bar
            qml_pivot_x = swing_hi[1][0] if len(swing_hi) > 1 else max(0, i - 1)
            lo_seg_start = max(qml_pivot_x, 0)
            neckline_short_fixed = float(L[lo_seg_start : i + 1].min())

        if sweep_dn and trend_bias == -1 and sow_ok:
            sweep_dn_lo = float(L[i])
            qml_long_lvl = float(prev_lo)
            qml_long_x = i
            qml_pivot_x = swing_lo[1][0] if len(swing_lo) > 1 else max(0, i - 1)
            hi_seg_start = max(qml_pivot_x, 0)
            neckline_long_fixed = float(H[hi_seg_start : i + 1].max())

        # Neckline = frozen at sweep bar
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

        # Order Block: walk back from i-1 to find last opposite-color candle
        def find_ob(direction: int) -> Optional[tuple[float, float, int]]:
            for k in range(1, cfg.ob_lookback + 1):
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

        # FVG most recent (bearish for shorts, bullish for longs), within last 5 bars
        def latest_fvg(direction: int) -> Optional[tuple[float, float]]:
            for k in range(0, 6):
                idx = i - k
                if idx - 3 < 0:
                    return None
                if direction == -1:  # bearish FVG: H[idx-1] < L[idx-3]
                    if H[idx - 1] < L[idx - 3]:
                        size = L[idx - 3] - H[idx - 1]
                        if size >= (A[idx] if not np.isnan(A[idx]) else 0) * cfg.fvg_atr_mul:
                            return float(L[idx - 3]), float(H[idx - 1])
                else:                # bullish FVG: L[idx-1] > H[idx-3]
                    if L[idx - 1] > H[idx - 3]:
                        size = L[idx - 1] - H[idx - 3]
                        if size >= (A[idx] if not np.isnan(A[idx]) else 0) * cfg.fvg_atr_mul:
                            return float(L[idx - 1]), float(H[idx - 3])
            return None

        def overlap(a1, a2, b1, b2) -> bool:
            return min(a1, a2) <= max(b1, b2) and max(a1, a2) >= min(b1, b2)

        # External range liquidity target = older opposite swing
        def ext_liq_low() -> Optional[float]:
            if len(swing_lo) < 2:
                return None
            return swing_lo[min(len(swing_lo) - 1, 3)][1]

        def ext_liq_high() -> Optional[float]:
            if len(swing_hi) < 2:
                return None
            return swing_hi[min(len(swing_hi) - 1, 3)][1]

        # Arm short setup
        if (
            armed_short is None
            and open_trade is None
            and choch_short
            and (not cfg.use_htf or htf_b == -1)
        ):
            ob = find_ob(-1)
            fvg_ok = True
            if cfg.use_fvg:
                fvg = latest_fvg(-1)
                if fvg is None or ob is None:
                    fvg_ok = False
                else:
                    fvg_ok = overlap(fvg[0], fvg[1], ob[0], ob[1])
            if ob is not None and fvg_ok:
                ob_hi, ob_lo, _ = ob
                qml_px = qml_short_lvl
                eq_px = (ob_hi + ob_lo) / 2
                entry_px = qml_px if cfg.entry_mode == "QML" else eq_px
                sl = sweep_up_hi + (A[i] if not np.isnan(A[i]) else 0) * cfg.sl_atr_mul
                tp = ext_liq_low()
                if (
                    entry_px is not None
                    and tp is not None
                    and sl > entry_px > tp
                ):
                    armed_short = ArmedSetup(-1, entry_px, sl, tp, i, sweep_up_hi)
                    qml_short_lvl = qml_short_x = sweep_up_hi = None
                    neckline_short_fixed = None

        # Arm long setup
        if (
            armed_long is None
            and open_trade is None
            and choch_long
            and (not cfg.use_htf or htf_b == 1)
        ):
            ob = find_ob(1)
            fvg_ok = True
            if cfg.use_fvg:
                fvg = latest_fvg(1)
                if fvg is None or ob is None:
                    fvg_ok = False
                else:
                    fvg_ok = overlap(fvg[0], fvg[1], ob[0], ob[1])
            if ob is not None and fvg_ok:
                ob_hi, ob_lo, _ = ob
                qml_px = qml_long_lvl
                eq_px = (ob_hi + ob_lo) / 2
                entry_px = qml_px if cfg.entry_mode == "QML" else eq_px
                sl = sweep_dn_lo - (A[i] if not np.isnan(A[i]) else 0) * cfg.sl_atr_mul
                tp = ext_liq_high()
                if (
                    entry_px is not None
                    and tp is not None
                    and sl < entry_px < tp
                ):
                    armed_long = ArmedSetup(1, entry_px, sl, tp, i, sweep_dn_lo)
                    qml_long_lvl = qml_long_x = sweep_dn_lo = None
                    neckline_long_fixed = None

        # Expire stale armed setups
        if armed_short and (i - armed_short.armed_bar) > cfg.zone_ttl:
            armed_short = None
        if armed_long and (i - armed_long.armed_bar) > cfg.zone_ttl:
            armed_long = None

        # ----- Manage open trade -----
        if open_trade is not None:
            if open_trade.direction == -1:
                # Short: SL above, TP below
                hit_sl = H[i] >= open_trade.sl
                hit_tp = L[i] <= open_trade.tp
                if hit_sl and hit_tp:
                    # Conservative: assume SL first (worst case)
                    exit_px = open_trade.sl
                    reason = "SL"
                elif hit_sl:
                    exit_px = open_trade.sl
                    reason = "SL"
                elif hit_tp:
                    exit_px = open_trade.tp
                    reason = "TP"
                else:
                    exit_px = None
                    reason = ""
                # Break-even
                if exit_px is None and cfg.be_rr > 0:
                    risk = open_trade.sl - open_trade.entry_price
                    if risk > 0 and (open_trade.entry_price - L[i]) >= cfg.be_rr * risk:
                        # raise stop to entry for next bars
                        open_trade.sl = min(open_trade.sl, open_trade.entry_price)
            else:
                hit_sl = L[i] <= open_trade.sl
                hit_tp = H[i] >= open_trade.tp
                if hit_sl and hit_tp:
                    exit_px = open_trade.sl
                    reason = "SL"
                elif hit_sl:
                    exit_px = open_trade.sl
                    reason = "SL"
                elif hit_tp:
                    exit_px = open_trade.tp
                    reason = "TP"
                else:
                    exit_px = None
                    reason = ""
                if exit_px is None and cfg.be_rr > 0:
                    risk = open_trade.entry_price - open_trade.sl
                    if risk > 0 and (H[i] - open_trade.entry_price) >= cfg.be_rr * risk:
                        open_trade.sl = max(open_trade.sl, open_trade.entry_price)

            if exit_px is not None:
                gross = (exit_px - open_trade.entry_price) * open_trade.direction * open_trade.qty
                cost = (open_trade.entry_price + exit_px) * open_trade.qty * fee
                pnl = gross - cost
                open_trade.exit_time = df.index[i]
                open_trade.exit_price = exit_px
                open_trade.exit_reason = reason
                open_trade.pnl = pnl
                open_trade.rr = pnl / max(open_trade.initial_risk, 1e-9)
                equity += pnl
                trades.append(open_trade)
                open_trade = None

        # ----- Try to fill armed setups -----
        if open_trade is None and armed_short is not None:
            # Limit short fills if H >= entry on this bar (price reaches up to entry)
            if H[i] >= armed_short.entry:
                entry_px = armed_short.entry
                # Skip if SL would also be hit on the same bar (immediate stop-out is bad fill)
                if H[i] < armed_short.sl:
                    risk = armed_short.sl - entry_px
                    qty = (equity * cfg.risk_per_trade) / max(risk, 1e-9)
                    open_trade = Trade(
                        symbol=symbol,
                        direction=-1,
                        entry_time=df.index[i],
                        entry_price=entry_px,
                        sl=armed_short.sl,
                        tp=armed_short.tp,
                        qty=qty,
                        initial_risk=risk * qty,
                    )
                armed_short = None

        if open_trade is None and armed_long is not None:
            if L[i] <= armed_long.entry:
                entry_px = armed_long.entry
                if L[i] > armed_long.sl:
                    risk = entry_px - armed_long.sl
                    qty = (equity * cfg.risk_per_trade) / max(risk, 1e-9)
                    open_trade = Trade(
                        symbol=symbol,
                        direction=1,
                        entry_time=df.index[i],
                        entry_price=entry_px,
                        sl=armed_long.sl,
                        tp=armed_long.tp,
                        qty=qty,
                        initial_risk=risk * qty,
                    )
                armed_long = None

        # Mark-to-market equity (simple: realised only)
        equity_curve[i] = equity

    return trades, pd.Series(equity_curve, index=df.index, name="equity")


# =============================================================================
# METRICS
# =============================================================================
def summarize(trades: list[Trade], curve: pd.Series, initial: float) -> dict:
    if not trades:
        return dict(
            trades=0, wins=0, losses=0, win_rate=0.0, pf=0.0,
            net_pct=0.0, avg_rr=0.0, max_dd_pct=0.0, expectancy_R=0.0,
        )
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    gross_win = sum(t.pnl for t in wins)
    gross_loss = -sum(t.pnl for t in losses)
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
    net = curve.iloc[-1] - initial
    peak = curve.cummax()
    dd = (curve - peak) / peak
    max_dd = dd.min() * 100
    avg_rr = float(np.mean([t.rr for t in trades]))
    return dict(
        trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate=100 * len(wins) / len(trades),
        pf=pf,
        net_pct=100 * net / initial,
        avg_rr=avg_rr,
        max_dd_pct=max_dd,
        expectancy_R=avg_rr,
    )


# =============================================================================
# DATA
# =============================================================================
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


def fetch(symbol: str, interval: str = "1h", period: str = "720d") -> Optional[pd.DataFrame]:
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
    return df


# =============================================================================
# DRIVER
# =============================================================================
def main() -> int:
    cfg = Config()
    rows = []
    all_trades: list[Trade] = []
    print(f"Backtesting QML strategy on {len(INSTRUMENTS)} instruments "
          f"(1h bars, ~720 days)\n")
    print(f"{'Symbol':<10} {'Bars':>6} {'Trades':>7} {'Win%':>6} "
          f"{'PF':>6} {'Net%':>8} {'AvgR':>6} {'MaxDD%':>8}")
    print("-" * 70)

    for sym in INSTRUMENTS:
        df = fetch(sym)
        if df is None or len(df) < 200:
            print(f"{sym:<10}  -- no data --")
            continue
        trades, curve = run_symbol(df, sym, cfg)
        all_trades.extend(trades)
        m = summarize(trades, curve, cfg.initial_equity)
        rows.append((sym, len(df), m))
        pf_str = "inf" if math.isinf(m["pf"]) else f"{m['pf']:.2f}"
        print(f"{sym:<10} {len(df):>6} {m['trades']:>7} "
              f"{m['win_rate']:>6.1f} {pf_str:>6} "
              f"{m['net_pct']:>+8.2f} {m['avg_rr']:>+6.2f} "
              f"{m['max_dd_pct']:>+8.2f}")

    print("-" * 70)
    if all_trades:
        # Aggregate (equal-risk pooled, not equity-compounded across symbols)
        wins = [t for t in all_trades if t.pnl > 0]
        losses = [t for t in all_trades if t.pnl <= 0]
        gw = sum(t.pnl for t in wins)
        gl = -sum(t.pnl for t in losses)
        pf = gw / gl if gl > 0 else float("inf")
        avgR = np.mean([t.rr for t in all_trades])
        wr = 100 * len(wins) / len(all_trades)
        pf_s = "inf" if math.isinf(pf) else f"{pf:.2f}"
        print(f"\nAGGREGATE  trades={len(all_trades)}  win%={wr:.1f}  "
              f"PF={pf_s}  avgR={avgR:+.2f}")

        # Top / bottom 5 by net %
        ranked = sorted(rows, key=lambda r: r[2]["net_pct"], reverse=True)
        print("\nTop 5 by Net %:")
        for sym, n, m in ranked[:5]:
            print(f"  {sym:<10} {m['net_pct']:+7.2f}%  PF={m['pf']:.2f}  "
                  f"trades={m['trades']}  WR={m['win_rate']:.1f}%")
        print("Bottom 5 by Net %:")
        for sym, n, m in ranked[-5:]:
            print(f"  {sym:<10} {m['net_pct']:+7.2f}%  PF={m['pf']:.2f}  "
                  f"trades={m['trades']}  WR={m['win_rate']:.1f}%")
    else:
        print("\nNo trades generated.")

    # Persist trade log
    if all_trades:
        out = pd.DataFrame([{
            "symbol": t.symbol,
            "dir": "L" if t.direction > 0 else "S",
            "entry_time": t.entry_time,
            "entry": t.entry_price,
            "sl": t.sl,
            "tp": t.tp,
            "exit_time": t.exit_time,
            "exit": t.exit_price,
            "reason": t.exit_reason,
            "pnl": t.pnl,
            "R": t.rr,
        } for t in all_trades])
        out.to_csv("backtest/trades.csv", index=False)
        print(f"\nTrade log written: backtest/trades.csv ({len(out)} rows)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
