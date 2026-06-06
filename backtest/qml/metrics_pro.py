"""Comprehensive performance and risk metrics.

Implements:
  - Win rate, Profit Factor, Payoff
  - CAGR, annualised vol, Sharpe, Sortino, Calmar
  - Probabilistic Sharpe Ratio (PSR) [Bailey & Lopez de Prado, 2012]
  - Deflated Sharpe Ratio (DSR) [Bailey & Lopez de Prado, 2014]
  - Max DD, Avg DD, Pain Index
  - Skew, Kurtosis, Best/Worst Day
  - Beta, Alpha, Information Ratio (vs benchmark)

References (paraphrased; do not quote verbatim):
  - Bailey, Lopez de Prado: "The Sharpe Ratio Efficient Frontier" (PSR)
  - Bailey, Lopez de Prado: "The Deflated Sharpe Ratio" (DSR)
  - Lopez de Prado, "Advances in Financial Machine Learning", ch. 11-14 (CPCV/PBO)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm, skew as _skew, kurtosis as _kurt


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------
def _to_daily_returns(equity: pd.Series) -> pd.Series:
    """Resample to daily and compute simple returns."""
    if not isinstance(equity.index, pd.DatetimeIndex):
        return pd.Series(dtype=float)
    daily = equity.resample("1D").last().dropna()
    return daily.pct_change().dropna()


def _drawdown_series(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return (equity - peak) / peak


def _drawdown_episodes(equity: pd.Series) -> list[float]:
    """Return list of trough drawdowns (negative numbers)."""
    dd = _drawdown_series(equity)
    eps = []
    in_dd = False
    cur_min = 0.0
    for v in dd.values:
        if v < 0:
            if not in_dd:
                in_dd = True
                cur_min = v
            else:
                cur_min = min(cur_min, v)
        else:
            if in_dd:
                eps.append(cur_min)
                in_dd = False
                cur_min = 0.0
    if in_dd:
        eps.append(cur_min)
    return eps


# -----------------------------------------------------------------------------
# core ratios
# -----------------------------------------------------------------------------
def sharpe(returns: pd.Series, periods_per_year: float = 252) -> float:
    if returns.empty or returns.std(ddof=1) == 0:
        return 0.0
    return float(returns.mean() / returns.std(ddof=1) * math.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: float = 252) -> float:
    if returns.empty:
        return 0.0
    downside = returns[returns < 0]
    dd = downside.std(ddof=1)
    if dd == 0 or math.isnan(dd):
        return 0.0
    return float(returns.mean() / dd * math.sqrt(periods_per_year))


def cagr(equity: pd.Series) -> float:
    if equity.empty or equity.iloc[0] <= 0:
        return 0.0
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def annual_vol(returns: pd.Series, periods_per_year: float = 252) -> float:
    return float(returns.std(ddof=1) * math.sqrt(periods_per_year)) if not returns.empty else 0.0


def max_dd(equity: pd.Series) -> float:
    return float(_drawdown_series(equity).min()) if not equity.empty else 0.0


def avg_dd(equity: pd.Series) -> float:
    eps = _drawdown_episodes(equity)
    return float(np.mean(eps)) if eps else 0.0


def pain_index(equity: pd.Series) -> float:
    """Mean absolute drawdown across the curve (Becker, 2006)."""
    dd = _drawdown_series(equity)
    return float(dd.abs().mean()) if not dd.empty else 0.0


def calmar(equity: pd.Series) -> float:
    mdd = abs(max_dd(equity))
    if mdd == 0:
        return 0.0
    return cagr(equity) / mdd


# -----------------------------------------------------------------------------
# Probabilistic / Deflated Sharpe (Bailey & Lopez de Prado)
# -----------------------------------------------------------------------------
def psr(returns: pd.Series, sr_benchmark: float = 0.0,
        periods_per_year: float = 252) -> float:
    """Probabilistic Sharpe Ratio.

    P(SR_true > SR_benchmark) given the observed sample.
    Uses the moment-aware standard error of the Sharpe estimate.
    """
    n = len(returns)
    if n < 5:
        return 0.0
    sr = returns.mean() / returns.std(ddof=1) if returns.std(ddof=1) > 0 else 0.0
    g3 = float(_skew(returns, bias=False))
    g4 = float(_kurt(returns, fisher=True, bias=False))
    sr_per_period = sr
    sr_b = sr_benchmark / math.sqrt(periods_per_year)
    se = math.sqrt(
        (1 - g3 * sr_per_period + (g4 / 4.0) * (sr_per_period ** 2)) / max(n - 1, 1)
    )
    if se == 0:
        return 1.0 if sr_per_period > sr_b else 0.0
    z = (sr_per_period - sr_b) / se
    return float(norm.cdf(z))


def deflated_sharpe(
    returns: pd.Series,
    n_trials: int = 1,
    sr_estimates: Optional[list[float]] = None,
    periods_per_year: float = 252,
) -> float:
    """Deflated Sharpe Ratio.

    Adjusts PSR for the multiple-testing bias from selecting the best of
    `n_trials` candidate strategies. If you pass `sr_estimates` (the cross-
    sectional Sharpe estimates from the trials), variance is taken from them;
    otherwise we assume a unit-variance prior across trials.
    """
    n = len(returns)
    if n < 5:
        return 0.0
    sr = returns.mean() / returns.std(ddof=1) if returns.std(ddof=1) > 0 else 0.0
    g3 = float(_skew(returns, bias=False))
    g4 = float(_kurt(returns, fisher=True, bias=False))

    if sr_estimates and len(sr_estimates) >= 2:
        sr_var = float(np.var(sr_estimates, ddof=1))
    else:
        sr_var = 1.0 / max(n - 1, 1)

    # expected max Sharpe of N IID trials with variance sr_var
    # E[SR_max] ~= sqrt(sr_var) * ((1 - euler) Phi^-1(1 - 1/N) + euler Phi^-1(1 - 1/(N*e)))
    euler = 0.5772156649
    if n_trials <= 1:
        sr0 = 0.0
    else:
        a = norm.ppf(1 - 1 / n_trials)
        b = norm.ppf(1 - 1 / (n_trials * math.e))
        sr0 = math.sqrt(sr_var) * ((1 - euler) * a + euler * b)

    se = math.sqrt(
        (1 - g3 * sr + (g4 / 4.0) * (sr ** 2)) / max(n - 1, 1)
    )
    if se == 0:
        return 1.0 if sr > sr0 else 0.0
    z = (sr - sr0) / se
    return float(norm.cdf(z))


# -----------------------------------------------------------------------------
# benchmark-relative metrics
# -----------------------------------------------------------------------------
def beta_alpha(returns: pd.Series, bench_returns: pd.Series,
               periods_per_year: float = 252) -> tuple[float, float]:
    """Daily beta + annualised alpha vs benchmark."""
    df = pd.concat([returns.rename("r"), bench_returns.rename("b")], axis=1).dropna()
    if len(df) < 5:
        return 0.0, 0.0
    cov = df.cov().iloc[0, 1]
    var = df["b"].var(ddof=1)
    beta = float(cov / var) if var > 0 else 0.0
    alpha_daily = df["r"].mean() - beta * df["b"].mean()
    alpha_annual = float((1 + alpha_daily) ** periods_per_year - 1)
    return beta, alpha_annual


def information_ratio(returns: pd.Series, bench_returns: pd.Series,
                      periods_per_year: float = 252) -> float:
    df = pd.concat([returns.rename("r"), bench_returns.rename("b")], axis=1).dropna()
    if len(df) < 5:
        return 0.0
    excess = df["r"] - df["b"]
    if excess.std(ddof=1) == 0:
        return 0.0
    return float(excess.mean() / excess.std(ddof=1) * math.sqrt(periods_per_year))


# -----------------------------------------------------------------------------
# trade metrics
# -----------------------------------------------------------------------------
def trade_metrics(trades: list) -> dict:
    if not trades:
        return dict(trades=0, wins=0, losses=0, win_rate=0.0,
                    profit_factor=0.0, payoff=0.0, expectancy_R=0.0,
                    avg_R=0.0, best_R=0.0, worst_R=0.0)
    n = len(trades)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    gw = sum(t.pnl for t in wins)
    gl = -sum(t.pnl for t in losses)
    pf = gw / gl if gl > 0 else float("inf")
    avg_win = (gw / len(wins)) if wins else 0.0
    avg_loss = (gl / len(losses)) if losses else 0.0
    payoff = avg_win / avg_loss if avg_loss > 0 else float("inf")
    rs = np.array([t.rr for t in trades])
    win_rate = len(wins) / n
    expectancy = (
        win_rate * (rs[rs > 0].mean() if (rs > 0).any() else 0.0)
        + (1 - win_rate) * (rs[rs <= 0].mean() if (rs <= 0).any() else 0.0)
    )
    return dict(
        trades=n,
        wins=len(wins),
        losses=len(losses),
        win_rate=100 * win_rate,
        profit_factor=pf,
        payoff=payoff,
        expectancy_R=float(expectancy),
        avg_R=float(rs.mean()),
        best_R=float(rs.max()),
        worst_R=float(rs.min()),
    )


# -----------------------------------------------------------------------------
# full panel
# -----------------------------------------------------------------------------
@dataclass
class FullMetrics:
    # trade
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    payoff: float = 0.0
    expectancy_R: float = 0.0
    avg_R: float = 0.0
    best_R: float = 0.0
    worst_R: float = 0.0
    # equity
    net_pct: float = 0.0
    cagr: float = 0.0
    annual_vol: float = 0.0
    # risk-adjusted
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    psr: float = 0.0
    deflated_sharpe: float = 0.0
    # drawdown
    max_dd_pct: float = 0.0
    avg_dd_pct: float = 0.0
    pain_index_pct: float = 0.0
    # distribution
    skew: float = 0.0
    kurtosis: float = 0.0
    best_day_pct: float = 0.0
    worst_day_pct: float = 0.0
    # vs benchmark
    beta: float = 0.0
    alpha_annual: float = 0.0
    information_ratio: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def full_panel(
    trades: list,
    equity: pd.Series,
    initial: float = 10_000.0,
    bench_returns: Optional[pd.Series] = None,
    n_trials: int = 1,
    sr_estimates: Optional[list[float]] = None,
) -> FullMetrics:
    m = FullMetrics(**trade_metrics(trades))
    if equity.empty:
        return m

    daily_ret = _to_daily_returns(equity)
    m.net_pct = 100 * (equity.iloc[-1] - initial) / initial
    m.cagr = cagr(equity)
    m.annual_vol = annual_vol(daily_ret)
    m.sharpe = sharpe(daily_ret)
    m.sortino = sortino(daily_ret)
    m.calmar = calmar(equity)
    m.psr = psr(daily_ret)
    m.deflated_sharpe = deflated_sharpe(daily_ret, n_trials=n_trials,
                                        sr_estimates=sr_estimates)
    m.max_dd_pct = 100 * abs(max_dd(equity))
    m.avg_dd_pct = 100 * abs(avg_dd(equity))
    m.pain_index_pct = 100 * pain_index(equity)
    if not daily_ret.empty:
        m.skew = float(_skew(daily_ret, bias=False))
        m.kurtosis = float(_kurt(daily_ret, fisher=True, bias=False))
        m.best_day_pct = 100 * float(daily_ret.max())
        m.worst_day_pct = 100 * float(daily_ret.min())
    if bench_returns is not None and not bench_returns.empty:
        m.beta, m.alpha_annual = beta_alpha(daily_ret, bench_returns)
        m.information_ratio = information_ratio(daily_ret, bench_returns)
    return m
