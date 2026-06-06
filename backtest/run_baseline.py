"""Baseline run: improved QML engine, default config, 20 instruments."""
from __future__ import annotations
import os
import sys
import math
from dataclasses import asdict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml import Config, Engine, fetch, INSTRUMENTS, summarize  # noqa
from qml.metrics import fmt_pf  # noqa


HEADER = (
    f"{'Symbol':<10} {'Bars':>6} {'Trades':>7} {'Win%':>6} "
    f"{'PF':>6} {'Net%':>8} {'AvgR':>6} {'Exp.R':>6} "
    f"{'MaxDD%':>8} {'Sharpe':>7} {'Sortino':>8} {'Calmar':>7}"
)


def main() -> int:
    cfg = Config()
    print("QML strategy — improved baseline")
    print(f"Config: {cfg.as_dict()}\n")
    print(HEADER)
    print("-" * len(HEADER))

    rows = []
    all_trades = []
    for sym in INSTRUMENTS:
        df = fetch(sym, interval="1h", period="720d")
        if df is None or len(df) < 200:
            print(f"{sym:<10}  -- no data --")
            continue
        engine = Engine(cfg)
        trades, curve = engine.run(df, sym)
        all_trades.extend(trades)
        m = summarize(trades, curve, cfg.initial_equity)
        rows.append((sym, len(df), m))
        print(
            f"{sym:<10} {len(df):>6} {m['trades']:>7} "
            f"{m['win_rate']:>6.1f} {fmt_pf(m['pf']):>6} "
            f"{m['net_pct']:>+8.2f} {m['avg_R']:>+6.2f} "
            f"{m['expectancy_R']:>+6.2f} {m['max_dd_pct']:>+8.2f} "
            f"{m['sharpe']:>+7.2f} {m['sortino']:>+8.2f} {m['calmar']:>+7.2f}"
        )

    print("-" * len(HEADER))
    if all_trades:
        wins = [t for t in all_trades if t.pnl > 0]
        losses = [t for t in all_trades if t.pnl <= 0]
        gw = sum(t.pnl for t in wins)
        gl = -sum(t.pnl for t in losses)
        pf = gw / gl if gl > 0 else float("inf")
        wr = 100 * len(wins) / len(all_trades)
        avg_R = sum(t.rr for t in all_trades) / len(all_trades)
        print(
            f"\nAGGREGATE  trades={len(all_trades)}  win%={wr:.1f}  "
            f"PF={fmt_pf(pf)}  avgR={avg_R:+.2f}"
        )

        ranked = sorted(rows, key=lambda r: r[2]["net_pct"], reverse=True)
        print("\nTop 5 by Net %:")
        for sym, _, m in ranked[:5]:
            print(
                f"  {sym:<10} {m['net_pct']:+7.2f}%  PF={fmt_pf(m['pf'])}  "
                f"trades={m['trades']}  WR={m['win_rate']:.1f}%  "
                f"Sharpe={m['sharpe']:+.2f}"
            )
        print("Bottom 5 by Net %:")
        for sym, _, m in ranked[-5:]:
            print(
                f"  {sym:<10} {m['net_pct']:+7.2f}%  PF={fmt_pf(m['pf'])}  "
                f"trades={m['trades']}  WR={m['win_rate']:.1f}%"
            )

    if all_trades:
        out = pd.DataFrame([{
            "symbol": t.symbol,
            "dir": "L" if t.direction > 0 else "S",
            "entry_time": t.entry_time,
            "entry": t.entry_price,
            "sl_initial": t.initial_sl,
            "sl_final": t.sl,
            "tp": t.tp,
            "exit_time": t.exit_time,
            "exit": t.exit_price,
            "reason": t.exit_reason,
            "partial_pnl": t.partial_pnl,
            "pnl": t.pnl,
            "R": t.rr,
        } for t in all_trades])
        out.to_csv("backtest/trades_baseline.csv", index=False)
        print(f"\nTrade log written: backtest/trades_baseline.csv ({len(out)} rows)")

    # also save symbol-level metrics
    if rows:
        sym_df = pd.DataFrame([
            dict(symbol=s, bars=n, **m) for s, n, m in rows
        ])
        sym_df.to_csv("backtest/symbols_baseline.csv", index=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
