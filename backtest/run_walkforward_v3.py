"""v3 walk-forward — same train/val/test methodology as v2 walk-forward.

Searches the v3 grid on TRAIN, picks best by VAL Calmar (PF >= 0.8 floor),
runs the picked config once on TEST. Compares against the v2 walkforward.csv
(if present) so we can quote the OOS delta.
"""
from __future__ import annotations
import itertools
import os
import sys
from dataclasses import replace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml import Config, Engine, fetch, INSTRUMENTS, summarize  # noqa
from qml.metrics import fmt_pf  # noqa


GRID = {
    "use_mtf_qml":          [False, True],
    "use_regime":           [False, True],
    "use_major_swings_for_tp": [False, True],
    "use_partial":          [True, False],
    "use_htf":              [True, False],
    "tp_mode":              ["ext_liq", "rr"],
}


def cfg_grid():
    keys = list(GRID.keys())
    base = Config(
        entry_mode="QML",
        use_fvg=False,
        fvg_atr_mul=0.0,
        min_rr=1.5,
    )
    for combo in itertools.product(*[GRID[k] for k in keys]):
        kw = dict(zip(keys, combo))
        cfg = replace(base, **kw)
        tag = "_".join(f"{k}={v}" for k, v in kw.items())
        yield tag, cfg


def split_3way(df: pd.DataFrame, train=0.5, val=0.25):
    n = len(df)
    i1 = int(n * train)
    i2 = int(n * (train + val))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


def main() -> int:
    grid_size = 1
    for v in GRID.values():
        grid_size *= len(v)
    print(f"v3 walk-forward — grid {grid_size} configs per symbol")

    rows = []
    for sym in INSTRUMENTS:
        df = fetch(sym, interval="1h", period="720d")
        if df is None or len(df) < 1000:
            print(f"  skip {sym}: insufficient data")
            continue
        train, val, test = split_3way(df)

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
            is_trades=is_metrics["trades"], is_pf=is_metrics["pf"],
            is_net=is_metrics["net_pct"], is_calmar=is_metrics["calmar"],
            val_trades=val_metrics["trades"], val_pf=val_metrics["pf"],
            val_net=val_metrics["net_pct"], val_calmar=val_metrics["calmar"],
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
    out.to_csv("backtest/walkforward_v3.csv", index=False)

    # Aggregate OOS
    print(f"\nOOS aggregate over {len(out)} instruments:")
    valid = out[out["oos_trades"] > 0]
    if not valid.empty:
        agg_trades = int(valid["oos_trades"].sum())
        avg_wr = (valid["oos_wr"] * valid["oos_trades"]).sum() / agg_trades
        avg_avgR = (valid["oos_avgR"] * valid["oos_trades"]).sum() / agg_trades
        pos_pf = valid[valid["oos_pf"] != float("inf")]["oos_pf"]
        mean_pf = pos_pf.mean() if not pos_pf.empty else 0.0
        median_pf = pos_pf.median() if not pos_pf.empty else 0.0
        winners = (valid["oos_net"] > 0).sum()
        lines = [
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
        for line in lines:
            print(line)
        with open("backtest/walkforward_v3_summary.txt", "w") as f:
            f.write("\n".join(lines))

    # v2 vs v3 comparison if v2 results exist
    if os.path.exists("backtest/walkforward.csv"):
        v2 = pd.read_csv("backtest/walkforward.csv")
        v3 = out
        merged = v2[["symbol", "oos_net", "oos_pf", "oos_avgR",
                     "oos_calmar", "oos_trades"]].rename(
            columns=lambda c: c if c == "symbol" else c + "_v2",
        ).merge(
            v3[["symbol", "oos_net", "oos_pf", "oos_avgR",
                "oos_calmar", "oos_trades"]].rename(
                columns=lambda c: c if c == "symbol" else c + "_v3",
            ),
            on="symbol", how="outer",
        )
        merged.to_csv("backtest/walkforward_v2_vs_v3.csv", index=False)
        print("\nv2 vs v3 OOS comparison (per symbol):")
        for _, r in merged.iterrows():
            sym = r["symbol"]
            d_net = (r["oos_net_v3"] or 0) - (r["oos_net_v2"] or 0)
            d_avgR = (r["oos_avgR_v3"] or 0) - (r["oos_avgR_v2"] or 0)
            print(
                f"  {sym:<10} net v2={r['oos_net_v2']:+6.2f}% "
                f"v3={r['oos_net_v3']:+6.2f}% delta={d_net:+6.2f}% | "
                f"avgR v2={r['oos_avgR_v2']:+.2f} v3={r['oos_avgR_v3']:+.2f} "
                f"delta={d_avgR:+.2f}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
