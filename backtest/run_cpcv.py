"""Combinatorial Purged Cross-Validation + Probability of Backtest Overfitting.

Per Lopez de Prado, "Advances in Financial Machine Learning" ch. 11-14.

For each survivor symbol, we score every (train_split, test_split) combination
of a config grid. PBO = fraction of splits where the IS-best config lands
below median on OOS.

Uses 1h bars (the strategy's native timeframe) over the full ~720 day cache.
With n_groups=6, k_test=2 we get C(6,2) = 15 splits per symbol.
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
from qml import Config, Engine, fetch  # noqa
from qml.cpcv import cpcv_splits, run_cpcv, pbo  # noqa
from qml.metrics_pro import full_panel  # noqa


SURVIVORS = [
    "BTC-USD", "ETH-USD", "SOL-USD",
    "EURUSD=X", "GBPUSD=X", "USDJPY=X",
    "^GSPC", "GC=F", "AAPL", "TSLA",
]

# Reduced grid: 16 configs instead of 64 to keep CPCV runs tractable
# (each combination of 6-choose-2 = 15 splits * 16 configs * 10 symbols = 2400 runs)
GRID = {
    "use_mtf_qml":          [False, True],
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


def score_sharpe(df_subset: pd.DataFrame, cfg: Config) -> float:
    """Score function: Sharpe ratio of the daily-resampled equity curve."""
    if len(df_subset) < 100:
        return float("nan")
    if df_subset.index.tz is not None:
        df_subset = df_subset.tz_localize(None)
    engine = Engine(cfg)
    trades, equity = engine.run(df_subset, "")
    if len(trades) < 3:
        return float("nan")
    m = full_panel(trades, equity, initial=cfg.initial_equity, n_trials=1)
    return m.sharpe


def main() -> int:
    print("=" * 90)
    print("CPCV + PBO ANALYSIS")
    print("=" * 90)
    grid = list(cfg_grid())
    n_groups = 6
    k_test = 2
    embargo_bars = 24 * 5    # 5 days embargo on 1h bars
    print(f"  Grid size       : {len(grid)} configs")
    print(f"  CPCV groups     : {n_groups}, k_test={k_test} -> "
          f"{len(list(itertools.combinations(range(n_groups), k_test)))} splits")
    print(f"  Embargo         : {embargo_bars} bars (5 days)")
    print(f"  Symbols         : {len(SURVIVORS)} survivors")
    print()

    rows = []
    pbo_summary = []
    for sym in SURVIVORS:
        df = fetch(sym, interval="1h", period="720d")
        if df is None:
            print(f"  no data: {sym}")
            continue
        if df.index.tz is not None:
            df = df.tz_localize(None)
        if len(df) < 1000:
            print(f"  {sym:<10} insufficient bars ({len(df)})")
            continue

        configs = [cfg for _, cfg in grid]
        print(f"  Running {sym} ({len(df)} bars)...")
        cpcv_df = run_cpcv(df, configs, score_sharpe,
                           n_groups=n_groups, k_test=k_test,
                           embargo=embargo_bars)
        if cpcv_df.empty:
            print(f"    no CPCV rows produced")
            continue
        cpcv_df["symbol"] = sym
        cpcv_df["config_tag"] = cpcv_df["config_id"].map(
            {i: tag for i, (tag, _) in enumerate(grid)}
        )
        rows.append(cpcv_df)

        # PBO for this symbol
        pbo_metrics = pbo(cpcv_df)
        pbo_summary.append(dict(symbol=sym, **pbo_metrics))
        print(f"    splits with rank: {pbo_metrics['n_splits']}, "
              f"PBO={pbo_metrics['pbo']:.2%}, "
              f"IS-OOS rank corr={pbo_metrics['is_oos_corr']:+.2f}, "
              f"median OOS rank of IS-best={pbo_metrics['median_oos_rank_of_is_best']:.0f}")

    if not rows:
        print("\nNo CPCV results produced.")
        return 1

    full = pd.concat(rows, ignore_index=True)
    full.to_csv("backtest/cpcv_full.csv", index=False)
    pbo_df = pd.DataFrame(pbo_summary)
    pbo_df.to_csv("backtest/cpcv_pbo.csv", index=False)
    print(f"\nWrote: backtest/cpcv_full.csv ({len(full)} rows)")
    print(f"Wrote: backtest/cpcv_pbo.csv  ({len(pbo_df)} symbols)")

    print("\n" + "=" * 90)
    print("AGGREGATE PBO ACROSS UNIVERSE:")
    print("=" * 90)
    if not pbo_df.empty:
        valid_pbo = pbo_df.dropna(subset=["pbo"])
        if not valid_pbo.empty:
            print(f"  symbols with PBO   : {len(valid_pbo)}")
            print(f"  mean PBO           : {valid_pbo['pbo'].mean():.2%}")
            print(f"  median PBO         : {valid_pbo['pbo'].median():.2%}")
            print(f"  mean IS-OOS corr   : {valid_pbo['is_oos_corr'].mean():+.3f}")
            print(f"  symbols PBO < 0.50 : {(valid_pbo['pbo'] < 0.5).sum()} (low overfit risk)")
            print(f"  symbols PBO > 0.50 : {(valid_pbo['pbo'] > 0.5).sum()} (high overfit risk)")
            print()
            print("  Per-symbol PBO sorted (low PBO = robust, high PBO = overfit):")
            for _, r in valid_pbo.sort_values("pbo").iterrows():
                flag = "ROBUST" if r["pbo"] < 0.5 else ("BORDER" if r["pbo"] < 0.6 else "OVERFIT")
                print(f"    {r['symbol']:<10} PBO={r['pbo']:>5.1%}  "
                      f"corr={r['is_oos_corr']:+.2f}  [{flag}]")

    # Aggregate IS-vs-OOS Sharpe scatter
    print("\n" + "=" * 90)
    print("OVERALL IS vs OOS SHARPE (across all (symbol, split, config) tuples):")
    print("=" * 90)
    valid = full.dropna()
    if not valid.empty:
        is_sr = valid["is_score"]
        oos_sr = valid["oos_score"]
        corr = is_sr.corr(oos_sr)
        rank_corr = is_sr.rank().corr(oos_sr.rank(), method="spearman")
        print(f"  N tuples            : {len(valid)}")
        print(f"  IS Sharpe   mean / median : {is_sr.mean():+.3f} / {is_sr.median():+.3f}")
        print(f"  OOS Sharpe  mean / median : {oos_sr.mean():+.3f} / {oos_sr.median():+.3f}")
        print(f"  Pearson IS-OOS corr       : {corr:+.3f}")
        print(f"  Spearman rank corr        : {rank_corr:+.3f}")
        print(f"  Decay (mean OOS - mean IS): {oos_sr.mean() - is_sr.mean():+.3f} Sharpe")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
