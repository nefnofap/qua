"""Performance metrics for the QML backtest."""
from __future__ import annotations
import math
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def equity_curve_from_trades(trades: list, initial: float, index: pd.Index) -> pd.Series:
    """Build a step equity curve indexed to the bar timeline.

    Realised PnL is added at each trade exit time, then forward-filled.
    """
    eq = pd.Series(initial, index=index, dtype=float)
    if not trades:
        return eq
    for t in trades:
        if t.exit_time is not None:
            try:
                eq.loc[t.exit_time:] += t.pnl
            except Exception:
                pass
    return eq


def _max_dd_duration(curve: pd.Series) -> int:
    """Bars under water from peak. 0 if never drew down."""
    peak = curve.cummax()
    underwater = curve < peak
    if not underwater.any():
        return 0
    # longest consecutive True run
    longest = cur = 0
    for v in underwater.values:
        if v:
            cur += 1
            longest = max(longest, cur)
        else:
            cur = 0
    return longest


def _sharpe(ret: pd.Series, periods_per_year: float) -> float:
    if ret.std(ddof=0) == 0 or len(ret) == 0:
        return 0.0
    return float(ret.mean() / ret.std(ddof=0) * math.sqrt(periods_per_year))


def _sortino(ret: pd.Series, periods_per_year: float) -> float:
    downside = ret[ret < 0]
    dd = downside.std(ddof=0)
    if dd == 0 or len(ret) == 0:
        return 0.0
    return float(ret.mean() / dd * math.sqrt(periods_per_year))


def summarize(
    trades: list,
    curve: pd.Series,
    initial: float,
    bars_per_year: float = 24 * 365,   # 1h default
) -> dict:
    """Aggregate metrics for one symbol's run."""
    if not trades:
        return dict(
            trades=0, wins=0, losses=0, win_rate=0.0, pf=0.0,
            payoff=0.0, expectancy_R=0.0, avg_R=0.0,
            net_pct=0.0, max_dd_pct=0.0, max_dd_bars=0,
            sharpe=0.0, sortino=0.0, calmar=0.0,
            best_R=0.0, worst_R=0.0,
            avg_hold_bars=0.0,
        )
    n = len(trades)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    gw = sum(t.pnl for t in wins)
    gl = -sum(t.pnl for t in losses)
    pf = gw / gl if gl > 0 else float("inf")
    avg_win = (gw / len(wins)) if wins else 0.0
    avg_loss = (gl / len(losses)) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else float("inf")

    rs = np.array([t.rr for t in trades], dtype=float)
    avg_R = float(rs.mean())
    win_rate = len(wins) / n
    expectancy_R = win_rate * (rs[rs > 0].mean() if (rs > 0).any() else 0.0) \
        + (1 - win_rate) * (rs[rs <= 0].mean() if (rs <= 0).any() else 0.0)

    net = curve.iloc[-1] - initial
    peak = curve.cummax()
    dd = (curve - peak) / peak
    max_dd_pct = float(dd.min() * 100)
    max_dd_bars = _max_dd_duration(curve)

    rets = curve.pct_change().fillna(0)
    sharpe = _sharpe(rets, bars_per_year)
    sortino = _sortino(rets, bars_per_year)
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-9)
    cagr = (curve.iloc[-1] / initial) ** (1 / years) - 1
    calmar = cagr / abs(max_dd_pct / 100) if max_dd_pct != 0 else 0.0

    holds = []
    for t in trades:
        if t.exit_time is not None and t.entry_time is not None:
            try:
                holds.append((t.exit_time - t.entry_time).total_seconds() / 3600.0)
            except Exception:
                pass
    avg_hold = float(np.mean(holds)) if holds else 0.0

    return dict(
        trades=n,
        wins=len(wins),
        losses=len(losses),
        win_rate=100 * win_rate,
        pf=pf,
        payoff=payoff,
        expectancy_R=float(expectancy_R),
        avg_R=avg_R,
        net_pct=100 * net / initial,
        max_dd_pct=max_dd_pct,
        max_dd_bars=int(max_dd_bars),
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        best_R=float(rs.max()),
        worst_R=float(rs.min()),
        avg_hold_bars=avg_hold,
    )


def fmt_pf(pf: float) -> str:
    return "inf" if math.isinf(pf) else f"{pf:.2f}"
