"""Walk-forward validation.

For each instrument:
  1. Split history into 3 disjoint segments: 50% train, 25% validation, 25% test.
  2. Search the same parameter grid as run_sweep.py on TRAIN.
  3. Pick the config with the highest VALIDATION Calmar (≥5 trades).
  4. Run that config on TEST and report OOS metrics.
  5. Aggregate.

Writes:
    backtest/walkforward.csv   - per-symbol IS / VAL / OOS metrics
    backtest/walkforward_summary.txt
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
        cfg = replace(base, **kw)
        cfg = replace(cfg, use_fvg=(kw["fvg_atr_mul"] > 0.0))
        tag = "_".join(f"{k}={v}" for k, v in kw.items())
        yield tag, cfg


def split_3way(df: pd.DataFrame, train=0.5, val=0.25):
    n = len(df)
    i1 = int(n * train)
    i2 = int(n * (train + val))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


def main() -> int:
    print(f"Walk-forward validation across {len(INSTRUMENTS)} instruments")
    print(f"Grid size: {sum(1 for _ in cfg_grid())} configs per symbol\n")

    rows = []
    for sym in INSTRUMENTS:
        df = fetch(sym, interval="1h", period="720d")
        if df is None or len(df) < 1000:
            print(f"  skip {sym}: insufficient data")
            continue
        train, val, test = split_3way(df)

        # Search over training/validation segments
        best_tag = None
        best_cfg = None
        best_val_calmar = float("-inf")
        is_metrics = None
        val_metrics = None
        for tag, cfg in cfg_grid():
            engine = Engine(cfg)
            t_train, c_train = engine.run(train, sym)
            if len(t_train) < 5:
                continue
            t_val, c_val = engine.run(val, sym)
            if len(t_val) < 3:
                continue
            mt = summarize(t_train, c_train, cfg.initial_equity)
            mv = summarize(t_val, c_val, cfg.initial_equity)
            # selection metric: validation Calmar with PF floor
            score = mv["calmar"] if mv["pf"] > 0.8 else float("-inf")
            if score > best_val_calmar:
                best_val_calmar = score
                best_tag = tag
                best_cfg = cfg
                is_metrics = mt
                val_metrics = mv

        if best_cfg is None:
            print(f"  {sym:<10} no viable config")
            continue

        engine = Engine(best_cfg)
        t_test, c_test = engine.run(test, sym)
        oos = summarize(t_test, c_test, best_cfg.initial_equity)
        rows.append(dict(
            symbol=sym, tag=best_tag,
            train_bars=len(train), val_bars=len(val), test_bars=len(test),
            is_trades=is_metrics["trades"], is_wr=is_metrics["win_rate"],
            is_pf=is_metrics["pf"], is_net=is_metrics["net_pct"],
            is_calmar=is_metrics["calmar"],
            val_trades=val_metrics["trades"], val_wr=val_metrics["win_rate"],
            val_pf=val_metrics["pf"], val_net=val_metrics["net_pct"],
            val_calmar=val_metrics["calmar"],
            oos_trades=oos["trades"], oos_wr=oos["win_rate"],
            oos_pf=oos["pf"], oos_net=oos["net_pct"],
            oos_avgR=oos["avg_R"], oos_maxdd=oos["max_dd_pct"],
            oos_sharpe=oos["sharpe"], oos_calmar=oos["calmar"],
        ))
        print(
            f"  {sym:<10} IS PF={fmt_pf(is_metrics['pf']):>6} "
            f"VAL PF={fmt_pf(val_metrics['pf']):>6} | "
            f"OOS trades={oos['trades']:>3} WR={oos['win_rate']:>5.1f}% "
            f"PF={fmt_pf(oos['pf']):>6} Net={oos['net_pct']:>+7.2f}% "
            f"AvgR={oos['avg_R']:+.2f} Sharpe={oos['sharpe']:+.2f}"
        )

    if not rows:
        print("\nNo walk-forward rows produced.")
        return 1

    out = pd.DataFrame(rows)
    out.to_csv("backtest/walkforward.csv", index=False)

    # Aggregate OOS
    summary_lines = []
    summary_lines.append(
        f"\nOOS aggregate over {len(out)} instruments:"
    )
    valid = out[out["oos_trades"] > 0]
    if not valid.empty:
        agg_trades = int(valid["oos_trades"].sum())
        # weighted by trade count where sensible
        avg_wr = (valid["oos_wr"] * valid["oos_trades"]).sum() / agg_trades
        avg_avgR = (valid["oos_avgR"] * valid["oos_trades"]).sum() / agg_trades
        # PF: aggregate gross win / loss requires per-trade — approximate via mean
        pos_pf = valid[valid["oos_pf"] != float("inf")]["oos_pf"]
        mean_pf = pos_pf.mean() if not pos_pf.empty else 0.0
        median_pf = pos_pf.median() if not pos_pf.empty else 0.0
        winners = (valid["oos_net"] > 0).sum()
        summary_lines += [
            f"  symbols with OOS trades : {len(valid)}",
            f"  symbols profitable OOS  : {winners} ({100*winners/len(valid):.1f}%)",
            f"  total OOS trades        : {agg_trades}",
            f"  trade-weighted OOS WR%  : {avg_wr:.1f}",
            f"  trade-weighted OOS AvgR : {avg_avgR:+.2f}",
            f"  mean / median OOS PF    : {mean_pf:.2f} / {median_pf:.2f}",
            f"  mean OOS Net%           : {valid['oos_net'].mean():+.2f}",
            f"  median OOS Net%         : {valid['oos_net'].median():+.2f}",
            f"  mean OOS Sharpe         : {valid['oos_sharpe'].mean():+.2f}",
            f"  mean OOS Calmar         : {valid['oos_calmar'].mean():+.2f}",
        ]
    print("\n".join(summary_lines))
    with open("backtest/walkforward_summary.txt", "w") as f:
        f.write("\n".join(summary_lines))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
