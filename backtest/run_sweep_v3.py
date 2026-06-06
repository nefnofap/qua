"""v3 parameter sweep — focused on the three new gates.

Holds the v2-best skeleton constant (entry_mode=QML, fvg_atr_mul=0 / FVG off,
min_rr=1.5) and sweeps the v3 dimensions plus the v2 knobs that interact with
them (use_partial, use_htf, tp_mode).

Grid:
    use_mtf_qml             : False | True
    use_regime              : False | True
    regime_lo / regime_hi   : (0.20, 0.85) | (0.30, 0.90)   # only when use_regime
    use_major_swings_for_tp : False | True
    use_partial             : True | False
    use_htf                 : True | False
    tp_mode                 : ext_liq | rr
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
    "regime_band":          [(0.20, 0.85), (0.30, 0.90)],
    "use_major_swings_for_tp": [False, True],
    "use_partial":          [True, False],
    "use_htf":              [True, False],
    "tp_mode":              ["ext_liq", "rr"],
}


def cfg_grid():
    keys = list(GRID.keys())
    # v2-best skeleton
    base = Config(
        entry_mode="QML",
        use_fvg=False,
        fvg_atr_mul=0.0,
        min_rr=1.5,
    )
    for combo in itertools.product(*[GRID[k] for k in keys]):
        kw = dict(zip(keys, combo))
        regime_lo, regime_hi = kw.pop("regime_band")
        cfg = replace(base, **kw, regime_lo=regime_lo, regime_hi=regime_hi)
        # If regime is off, the band setting is meaningless — collapse to one tag.
        if not cfg.use_regime:
            band_tag = "off"
        else:
            band_tag = f"{regime_lo:.2f}-{regime_hi:.2f}"
        tag = (
            f"mtf={cfg.use_mtf_qml}_regime={cfg.use_regime}_band={band_tag}"
            f"_majorTP={cfg.use_major_swings_for_tp}_partial={cfg.use_partial}"
            f"_htf={cfg.use_htf}_tp={cfg.tp_mode}"
        )
        yield tag, cfg


def main() -> int:
    n = 1
    for v in GRID.values():
        n *= len(v)
    # Dedupe regime-off duplicates (band 0.20-0.85 vs 0.30-0.90 are identical)
    print(f"v3 sweep — {n} raw combos per symbol "
          f"(regime-off bands collapse to one effective config)")

    data = {}
    for sym in INSTRUMENTS:
        df = fetch(sym, interval="1h", period="720d")
        if df is None or len(df) < 200:
            print(f"  no data: {sym}")
            continue
        data[sym] = df

    rows = []
    seen_tags_per_sym: dict[str, set[str]] = {sym: set() for sym in data}
    for sym, df in data.items():
        for tag, cfg in cfg_grid():
            if tag in seen_tags_per_sym[sym]:
                continue
            seen_tags_per_sym[sym].add(tag)
            engine = Engine(cfg)
            trades, curve = engine.run(df, sym)
            if not trades:
                continue
            m = summarize(trades, curve, cfg.initial_equity)
            row = dict(
                symbol=sym, tag=tag,
                use_mtf_qml=cfg.use_mtf_qml,
                use_regime=cfg.use_regime,
                regime_lo=cfg.regime_lo,
                regime_hi=cfg.regime_hi,
                use_major_swings_for_tp=cfg.use_major_swings_for_tp,
                use_partial=cfg.use_partial,
                use_htf=cfg.use_htf,
                tp_mode=cfg.tp_mode,
            )
            row.update(m)
            rows.append(row)
        print(f"  done {sym}")

    df_all = pd.DataFrame(rows)
    df_all.to_csv("backtest/sweep_v3_full.csv", index=False)
    print(f"\nFull v3 grid: {len(df_all)} rows -> backtest/sweep_v3_full.csv")

    # Best per symbol by Calmar (>=5 trades floor)
    best_rows = []
    for sym, sub in df_all.groupby("symbol"):
        sub = sub[sub["trades"] >= 5].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["calmar", "pf"], ascending=False)
        best_rows.append(sub.iloc[0])
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv("backtest/sweep_v3_best.csv", index=False)

    print("\nBest v3 config per symbol (by Calmar):")
    header = (
        f"{'Symbol':<10} {'Trades':>6} {'Win%':>6} {'PF':>6} "
        f"{'Net%':>8} {'AvgR':>6} {'MaxDD%':>8} {'Sharpe':>7} "
        f"{'Calmar':>7}  Tag"
    )
    print(header)
    print("-" * len(header))
    for _, r in best_df.sort_values("calmar", ascending=False).iterrows():
        print(
            f"{r['symbol']:<10} {int(r['trades']):>6} "
            f"{r['win_rate']:>6.1f} {fmt_pf(r['pf']):>6} "
            f"{r['net_pct']:>+8.2f} {r['avg_R']:>+6.2f} "
            f"{r['max_dd_pct']:>+8.2f} {r['sharpe']:>+7.2f} "
            f"{r['calmar']:>+7.2f}  {r['tag']}"
        )

    # Per-switch attribution
    print("\nPer-switch attribution (mean across all rows with >=10 trades):")
    sub = df_all[df_all["trades"] >= 10].copy()
    if not sub.empty:
        for col in ["use_mtf_qml", "use_regime",
                    "use_major_swings_for_tp", "use_partial",
                    "use_htf", "tp_mode"]:
            g = sub.groupby(col)[["calmar", "pf", "net_pct",
                                  "win_rate", "trades"]].mean().round(2)
            print(f"\n--- {col} ---")
            print(g.to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
