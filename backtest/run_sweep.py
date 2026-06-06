"""Parameter sweep across the 20 instruments.

Grid:
    entry_mode      : QML | EQ
    use_partial     : True | False
    use_htf         : True | False
    tp_mode         : ext_liq | rr (rr=3.0)
    fvg_atr_mul     : 0.0 | 0.10 | 0.25
    min_rr          : 1.5 | 2.0

Per-symbol best config (by Calmar) is written to backtest/sweep_best.csv.
Full grid results are written to backtest/sweep_full.csv.
"""
from __future__ import annotations
import os
import sys
import itertools
from dataclasses import replace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml import Config, Engine, fetch, INSTRUMENTS, summarize  # noqa
from qml.metrics import fmt_pf  # noqa


GRID = {
    "entry_mode": ["QML", "EQ"],
    "use_partial": [True, False],
    "use_htf": [True, False],
    "tp_mode": ["ext_liq", "rr"],
    "fvg_atr_mul": [0.0, 0.10, 0.25],
    "min_rr": [1.5, 2.0],
}


def cfg_grid():
    keys = list(GRID.keys())
    base = Config()
    for combo in itertools.product(*[GRID[k] for k in keys]):
        kw = dict(zip(keys, combo))
        # If FVG threshold is 0, switch off the gate so we don't reject everything
        # for OB-only confluence (the overlap check still runs).
        cfg = replace(base, **kw)
        if kw["fvg_atr_mul"] == 0.0:
            cfg = replace(cfg, use_fvg=False)
        else:
            cfg = replace(cfg, use_fvg=True)
        # Tag for output
        tag = "_".join(f"{k}={v}" for k, v in kw.items())
        yield tag, cfg


def main() -> int:
    rows = []
    print(f"Sweep grid: "
          f"{[len(v) for v in GRID.values()]} → "
          f"{1 if not GRID else 1 * 1 if False else 1} "
          f"combos per symbol")
    n_combos = 1
    for v in GRID.values():
        n_combos *= len(v)
    print(f"Total combos per symbol: {n_combos}")
    print(f"Total runs: {n_combos * len(INSTRUMENTS)}\n")

    # Pre-load data once
    data = {}
    for sym in INSTRUMENTS:
        df = fetch(sym, interval="1h", period="720d")
        if df is None or len(df) < 200:
            print(f"  no data: {sym}")
            continue
        data[sym] = df

    for sym, df in data.items():
        for tag, cfg in cfg_grid():
            engine = Engine(cfg)
            trades, curve = engine.run(df, sym)
            if not trades:
                continue
            m = summarize(trades, curve, cfg.initial_equity)
            row = dict(symbol=sym, tag=tag, **{k: v for k, v in cfg.as_dict().items()
                       if k in GRID})
            row.update(m)
            rows.append(row)
        print(f"  done {sym}")

    df_all = pd.DataFrame(rows)
    df_all.to_csv("backtest/sweep_full.csv", index=False)
    print(f"\nFull grid: {len(df_all)} rows -> backtest/sweep_full.csv")

    # Best per symbol by Calmar (with sanity floor on trades)
    best_rows = []
    for sym, sub in df_all.groupby("symbol"):
        sub = sub[sub["trades"] >= 5].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["calmar", "pf"], ascending=False)
        best_rows.append(sub.iloc[0])
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv("backtest/sweep_best.csv", index=False)

    print("\nBest config per symbol (by Calmar):")
    print(
        f"{'Symbol':<10} {'Trades':>6} {'Win%':>6} {'PF':>6} "
        f"{'Net%':>8} {'AvgR':>6} {'MaxDD%':>8} {'Sharpe':>7} "
        f"{'Calmar':>7}  Tag"
    )
    for _, r in best_df.sort_values("calmar", ascending=False).iterrows():
        print(
            f"{r['symbol']:<10} {int(r['trades']):>6} "
            f"{r['win_rate']:>6.1f} {fmt_pf(r['pf']):>6} "
            f"{r['net_pct']:>+8.2f} {r['avg_R']:>+6.2f} "
            f"{r['max_dd_pct']:>+8.2f} {r['sharpe']:>+7.2f} "
            f"{r['calmar']:>+7.2f}  {r['tag']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
