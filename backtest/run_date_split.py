"""Period-split backtest with comprehensive risk metrics.

  In-sample window  : 2020-01-01 to 2023-12-31  (IS, ~1000 daily bars)
  Forward test      : 2024-01-01 to 2025-12-31  (OOS / forward, ~520 bars)

For each survivor symbol:
  1. Fetch daily bars (long history)
  2. Run v3 grid on IS, pick best config by Calmar (PF >= 1.0, >= 3 trades)
  3. Forward-test the picked config on 2024-2025
  4. Compute full metrics panel on both windows
  5. Replay forward fills through a shared-equity portfolio
"""
from __future__ import annotations
import itertools
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml import Config, Engine  # noqa
from qml.data_long import fetch_long  # noqa
from qml.portfolio import PortfolioConfig, replay, equity_curve  # noqa
from qml.metrics_pro import full_panel  # noqa


SURVIVORS = [
    "BTC-USD", "ETH-USD", "SOL-USD",
    "EURUSD=X", "GBPUSD=X", "USDJPY=X",
    "^GSPC", "GC=F", "AAPL", "TSLA",
]
BENCHMARK = "SPY"

GRID = {
    "use_mtf_qml":          [False, True],
    "use_regime":           [False, True],
    "use_major_swings_for_tp": [False, True],
    "use_partial":          [True, False],
    "use_htf":              [True, False],
    "tp_mode":              ["ext_liq", "rr"],
}


def cfg_grid_for_daily():
    """Yield (tag, Config) pairs adjusted for DAILY bars.

    On daily data: MTF resamples to 1W (weekly); HTF EMA stays daily but a
    1D resample of daily is identity.
    """
    keys = list(GRID.keys())
    base = Config(
        entry_mode="QML",
        use_fvg=False,
        fvg_atr_mul=0.0,
        min_rr=1.5,
        mtf_resample="1W",      # weekly HTF when input is daily
        htf_resample="1W",      # weekly EMA bias when input is daily
        regime_window=10,        # short-window vol on daily
        regime_pct_lookback=120,
        ext_liq_lookback=20,    # ~1 month of daily bars
    )
    for combo in itertools.product(*[GRID[k] for k in keys]):
        kw = dict(zip(keys, combo))
        cfg = replace(base, **kw)
        tag = "_".join(f"{k}={v}" for k, v in kw.items())
        yield tag, cfg


def select_best_is(df_is: pd.DataFrame, sym: str) -> tuple[str, Config, dict]:
    """Run grid on IS, return (best_tag, best_cfg, IS metrics)."""
    best_tag = None
    best_cfg = None
    best_metric = float("-inf")
    best_metrics = None
    for tag, cfg in cfg_grid_for_daily():
        engine = Engine(cfg)
        trades, equity = engine.run(df_is, sym)
        if len(trades) < 3:
            continue
        m = full_panel(trades, equity, initial=cfg.initial_equity, n_trials=1)
        if m.profit_factor < 1.0:
            continue
        # selection metric: Calmar
        score = m.calmar
        if score > best_metric:
            best_metric = score
            best_tag = tag
            best_cfg = cfg
            best_metrics = m
    return best_tag, best_cfg, best_metrics


def main() -> int:
    is_start = "2020-01-01"
    is_end = "2024-01-01"
    fwd_start = "2024-01-01"
    fwd_end = "2026-01-01"

    print("=" * 100)
    print(f"DATE-SPLIT BACKTEST")
    print(f"  In-sample : {is_start} -> {is_end}")
    print(f"  Forward   : {fwd_start} -> {fwd_end}")
    print(f"  Universe  : {len(SURVIVORS)} survivors  (benchmark: {BENCHMARK})")
    print("=" * 100)

    # Benchmark series for beta/alpha/IR
    bench_df = fetch_long(BENCHMARK, start="2019-12-01", end="2026-01-01", interval="1d")
    bench_returns = bench_df["Close"].pct_change().dropna() if bench_df is not None else None

    # Run per-symbol IS selection + forward test
    is_results = []
    fwd_results = []
    forward_trade_lists = {}
    for sym in SURVIVORS:
        df = fetch_long(sym, start="2019-12-01", end="2026-01-01", interval="1d")
        if df is None or len(df) < 200:
            print(f"  no data: {sym}")
            continue
        df_is = df.loc[is_start:is_end]
        df_fwd = df.loc[fwd_start:fwd_end]
        if len(df_is) < 100 or len(df_fwd) < 100:
            print(f"  {sym:<10} insufficient bars: IS={len(df_is)}, FWD={len(df_fwd)}")
            continue

        tag, cfg, m_is = select_best_is(df_is, sym)
        if cfg is None:
            print(f"  {sym:<10} IS: no viable config")
            continue

        # Forward test
        eng = Engine(cfg)
        trades_fwd, eq_fwd = eng.run(df_fwd, sym)
        forward_trade_lists[sym] = trades_fwd

        # Compute forward metrics with benchmark
        bench_slice = bench_returns.loc[fwd_start:fwd_end] if bench_returns is not None else None
        m_fwd = full_panel(trades_fwd, eq_fwd, initial=cfg.initial_equity,
                           bench_returns=bench_slice, n_trials=64)

        is_results.append(dict(
            symbol=sym, tag=tag,
            is_trades=m_is.trades, is_wr=m_is.win_rate, is_pf=m_is.profit_factor,
            is_net=m_is.net_pct, is_sharpe=m_is.sharpe, is_calmar=m_is.calmar,
            is_max_dd=m_is.max_dd_pct,
        ))
        fwd_results.append(dict(
            symbol=sym, tag=tag, **m_fwd.as_dict(),
        ))

        print(f"  {sym:<10} IS: PF={m_is.profit_factor:.2f} Calmar={m_is.calmar:.2f} | "
              f"FWD trades={m_fwd.trades:>3} WR={m_fwd.win_rate:>5.1f}% "
              f"PF={m_fwd.profit_factor:>5.2f} Net={m_fwd.net_pct:>+6.2f}% "
              f"Sharpe={m_fwd.sharpe:>+5.2f} Calmar={m_fwd.calmar:>+5.2f} "
              f"MaxDD={m_fwd.max_dd_pct:>5.2f}%")

    # Persist per-symbol tables
    if is_results:
        pd.DataFrame(is_results).to_csv("backtest/date_split_is.csv", index=False)
    if fwd_results:
        pd.DataFrame(fwd_results).to_csv("backtest/date_split_forward.csv", index=False)

    # Aggregate forward (independent books, no compounding)
    print("\n" + "=" * 100)
    print("FORWARD AGGREGATE (independent books — equal-risk per-trade, no shared compounding):")
    if fwd_results:
        df_fwd = pd.DataFrame(fwd_results)
        valid = df_fwd[df_fwd["trades"] > 0]
        positive = (valid["net_pct"] > 0).sum()
        print(f"  symbols traded     : {len(valid)} / {len(df_fwd)}")
        print(f"  symbols profitable : {positive} ({100*positive/max(len(valid),1):.1f}%)")
        print(f"  total fwd trades   : {valid['trades'].sum()}")
        print(f"  trade-weighted WR% : {(valid['win_rate']*valid['trades']).sum()/max(valid['trades'].sum(),1):.1f}")
        print(f"  trade-weighted AvgR: {(valid['avg_R']*valid['trades']).sum()/max(valid['trades'].sum(),1):+.2f}")
        print(f"  mean / median Net% : {valid['net_pct'].mean():+.2f}  /  {valid['net_pct'].median():+.2f}")
        print(f"  mean / median Sharpe: {valid['sharpe'].mean():+.2f}  /  {valid['sharpe'].median():+.2f}")
        print(f"  mean / median Calmar: {valid['calmar'].mean():+.2f}  /  {valid['calmar'].median():+.2f}")
        print(f"  mean PSR           : {valid['psr'].mean():.2%}")
        print(f"  mean DSR (n=64 trials): {valid['deflated_sharpe'].mean():.2%}")

    # ---- Forward portfolio replay ----
    print("\n" + "=" * 100)
    print("FORWARD PORTFOLIO (shared-equity, max_concurrent=4):")
    pcfg = PortfolioConfig(initial_equity=10_000, risk_per_trade=0.01,
                           max_concurrent=4)
    fills, _ = replay(forward_trade_lists, pcfg)
    accepted = [f for f in fills if not f.rejected]
    rejected = [f for f in fills if f.rejected]
    print(f"  accepted: {len(accepted)}  rejected: {len(rejected)}")

    if accepted:
        # Build the bar index from forward window (use BTC index since it's continuous)
        btc_fwd = fetch_long("BTC-USD", start="2019-12-01", end="2026-01-01", interval="1d").loc[fwd_start:fwd_end]
        eq = equity_curve(accepted, pcfg, btc_fwd.index)

        class _T:
            pass
        fake_trades = []
        for f in accepted:
            t = _T()
            t.pnl = f.pnl
            t.rr = f.rr
            t.entry_time = f.entry_time
            t.exit_time = f.exit_time
            fake_trades.append(t)

        bench_fwd = bench_returns.loc[fwd_start:fwd_end] if bench_returns is not None else None
        m = full_panel(fake_trades, eq, initial=pcfg.initial_equity,
                       bench_returns=bench_fwd, n_trials=64)

        print(f"\n  Final equity      : ${eq.iloc[-1]:,.2f}  ({m.net_pct:+.2f}%)")
        print(f"  Trades / WR / PF  : {m.trades} / {m.win_rate:.1f}% / {m.profit_factor:.2f}")
        print(f"  AvgR / Best/Worst : {m.avg_R:+.2f} / {m.best_R:+.2f} / {m.worst_R:+.2f}")
        print(f"  CAGR / Vol        : {100*m.cagr:.2f}% / {100*m.annual_vol:.2f}%")
        print(f"  Sharpe / Sortino  : {m.sharpe:+.2f} / {m.sortino:+.2f}")
        print(f"  Calmar / Pain     : {m.calmar:+.2f} / {m.pain_index_pct:.2f}%")
        print(f"  PSR / DSR (n=64)  : {m.psr:.2%} / {m.deflated_sharpe:.2%}")
        print(f"  Max DD / Avg DD   : {m.max_dd_pct:.2f}% / {m.avg_dd_pct:.2f}%")
        print(f"  Skew / Kurt       : {m.skew:+.2f} / {m.kurtosis:+.2f}")
        print(f"  Best/Worst day    : {m.best_day_pct:+.2f}% / {m.worst_day_pct:+.2f}%")
        print(f"  Beta / Alpha      : {m.beta:+.2f} / {100*m.alpha_annual:+.2f}%")
        print(f"  Information Ratio : {m.information_ratio:+.2f}")

        os.makedirs("backtest/date_split_artifacts", exist_ok=True)
        eq.to_csv("backtest/date_split_artifacts/forward_equity.csv")
        with open("backtest/date_split_artifacts/forward_metrics.json", "w") as f:
            json.dump(m.as_dict(), f, indent=2, default=str)
        rows = [dict(symbol=f.symbol, dir=f.direction,
                     entry_time=f.entry_time, exit_time=f.exit_time,
                     entry=f.entry_price, exit=f.exit_price,
                     pnl=f.pnl, rr=f.rr, equity_after=f.equity_after,
                     concurrent=f.open_concurrent)
                for f in accepted]
        pd.DataFrame(rows).to_csv("backtest/date_split_artifacts/forward_fills.csv",
                                  index=False)
        print(f"\n  Wrote: backtest/date_split_artifacts/{{forward_equity.csv,forward_metrics.json,forward_fills.csv}}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
