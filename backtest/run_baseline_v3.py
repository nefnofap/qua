"""v3 baseline runs — three flagship configs + v2-default reference.

Config A: v2-default (regression test; should match v2 exactly)
Config B: v3-conservative (FVG off + HTF + ext_liq + major-swings TP)
Config C: v3-mtf (B plus MTF-QML stacked confluence)
Config D: v3-regime (B plus realised-vol regime band 20%-85%)
Config E: v3-all (B + MTF + regime + major-swings)
"""
from __future__ import annotations
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml import Config, Engine, fetch, INSTRUMENTS, summarize  # noqa
from qml.metrics import fmt_pf  # noqa


def base_config_a() -> Config:
    return Config()  # v2 default


def base_config_b() -> Config:
    return Config(
        entry_mode="QML",
        use_partial=True,
        use_htf=True,
        tp_mode="ext_liq",
        ext_liq_lookback=50,
        fvg_atr_mul=0.0,
        use_fvg=False,
        min_rr=2.0,
        partial_at_rr=1.0,
        trail_atr_mul=2.0,
        use_major_swings_for_tp=True,
    )


def base_config_c() -> Config:
    cfg = base_config_b()
    cfg.use_mtf_qml = True
    return cfg


def base_config_d() -> Config:
    cfg = base_config_b()
    cfg.use_regime = True
    cfg.regime_lo = 0.20
    cfg.regime_hi = 0.85
    return cfg


def base_config_e() -> Config:
    cfg = base_config_b()
    cfg.use_mtf_qml = True
    cfg.use_regime = True
    cfg.regime_lo = 0.20
    cfg.regime_hi = 0.85
    return cfg


CONFIGS = {
    "A_v2_default":    base_config_a(),
    "B_v3_swings_only": base_config_b(),
    "C_v3_mtf":        base_config_c(),
    "D_v3_regime":     base_config_d(),
    "E_v3_all_on":     base_config_e(),
}


def run_one(name: str, cfg: Config) -> pd.DataFrame:
    rows = []
    all_trades = []
    for sym in INSTRUMENTS:
        df = fetch(sym, interval="1h", period="720d")
        if df is None or len(df) < 200:
            continue
        engine = Engine(cfg)
        trades, curve = engine.run(df, sym)
        all_trades.extend(trades)
        m = summarize(trades, curve, cfg.initial_equity)
        rows.append(dict(config=name, symbol=sym, bars=len(df), **m))
    df_rows = pd.DataFrame(rows)

    # Aggregate
    if all_trades:
        wins = [t for t in all_trades if t.pnl > 0]
        losses = [t for t in all_trades if t.pnl <= 0]
        gw = sum(t.pnl for t in wins)
        gl = -sum(t.pnl for t in losses)
        pf = gw / gl if gl > 0 else float("inf")
        wr = 100 * len(wins) / len(all_trades)
        avg_R = sum(t.rr for t in all_trades) / len(all_trades)
        positive_syms = (df_rows["net_pct"] > 0).sum()
        n_syms = len(df_rows)
        print(
            f"{name:<18}  trades={len(all_trades):>4}  WR={wr:>5.1f}%  "
            f"PF={fmt_pf(pf):>5}  avgR={avg_R:>+5.2f}  "
            f"profit_syms={positive_syms}/{n_syms}  "
            f"mean_net={df_rows['net_pct'].mean():>+6.2f}%  "
            f"med_net={df_rows['net_pct'].median():>+6.2f}%  "
            f"mean_calmar={df_rows['calmar'].mean():>+5.2f}"
        )
    return df_rows


def main() -> int:
    print("v3 BASELINE COMPARISON\n")
    print(f"{'Config':<18}  Aggregate metrics")
    print("-" * 110)
    all_rows = []
    for name, cfg in CONFIGS.items():
        df_rows = run_one(name, cfg)
        all_rows.append(df_rows)
    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv("backtest/baseline_v3.csv", index=False)
    print(f"\nWritten backtest/baseline_v3.csv ({len(out)} symbol-rows)")

    # Per-symbol comparison: ranking of v3 configs by Calmar
    print("\nPer-symbol Calmar comparison (best config per symbol):")
    per_sym = out.pivot_table(
        index="symbol", columns="config", values="calmar", aggfunc="mean",
    ).round(2)
    print(per_sym.to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
