"""Portfolio backtest of the 10 OOS-survivor curated set.

Two scenarios:
  A. Full historical 1h window (2024-06 -> 2026-06) using each symbol's
     walk-forward-picked config. Evaluates against the FULL cache.
  B. OOS-only (last 25%) using each symbol's walk-forward config,
     replayed through a shared-equity book.
"""
from __future__ import annotations
import json
import os
import sys
from dataclasses import asdict, replace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qml import Config, Engine, fetch  # noqa
from qml.portfolio import PortfolioConfig, replay, equity_curve  # noqa
from qml.metrics_pro import full_panel  # noqa


def parse_tag(tag: str) -> dict:
    """Parse a sweep_v3 tag.

    Format: '<key1>=<val1>_<key2>=<val2>_...' where keys themselves contain
    underscores. We split by walking known keys and finding their `=` markers.
    """
    known_keys = [
        "use_mtf_qml",
        "use_regime",
        "use_major_swings_for_tp",
        "use_partial",
        "use_htf",
        "tp_mode",
        "entry_mode",
        "use_fvg",
        "fvg_atr_mul",
        "min_rr",
    ]

    # Find each key's start index in the tag
    positions = []  # (start_idx, key)
    for k in known_keys:
        marker = k + "="
        idx = 0
        while True:
            i = tag.find(marker, idx)
            if i < 0:
                break
            # Must be at start or preceded by '_'
            if i == 0 or tag[i - 1] == "_":
                positions.append((i, k))
            idx = i + len(marker)
    positions.sort()

    out = {}
    for j, (start, k) in enumerate(positions):
        val_start = start + len(k) + 1  # skip "<k>="
        val_end = positions[j + 1][0] - 1 if j + 1 < len(positions) else len(tag)
        # -1 strips the trailing '_' separator
        val = tag[val_start:val_end]
        if val.endswith("_"):
            val = val[:-1]
        if val == "True":
            v = True
        elif val == "False":
            v = False
        else:
            try:
                v = int(val)
            except ValueError:
                try:
                    v = float(val)
                except ValueError:
                    v = val
        out[k] = v
    return out


def cfg_from_walkforward_tag(tag: str) -> Config:
    """Walk-forward tags use the format from run_walkforward_v3.py."""
    base = Config(
        entry_mode="QML",
        use_fvg=False,
        fvg_atr_mul=0.0,
        min_rr=1.5,
    )
    kw = parse_tag(tag)
    # only keep keys we know about
    safe_keys = {f.name for f in __import__("dataclasses").fields(Config)}
    kw = {k: v for k, v in kw.items() if k in safe_keys}
    return replace(base, **kw)


def main() -> int:
    survivors = pd.read_csv("backtest/portfolio_survivors.csv")
    print(f"Loaded {len(survivors)} survivors:")
    print(survivors[["symbol", "oos_trades", "oos_net", "oos_pf", "oos_avgR"]].to_string(index=False))
    print()

    # Build per-symbol Config from walk-forward tag
    cfgs = {row.symbol: cfg_from_walkforward_tag(row.tag) for _, row in survivors.iterrows()}
    for sym, c in cfgs.items():
        print(f"  {sym:<10} mtf={c.use_mtf_qml} regime={c.use_regime} "
              f"majorTP={c.use_major_swings_for_tp} partial={c.use_partial} "
              f"htf={c.use_htf} tp={c.tp_mode}")
    print()

    # Run engine on each symbol, full window
    print("Running per-symbol engines on full 1h cache...")
    trade_lists = {}
    full_index = None
    for sym, cfg in cfgs.items():
        df = fetch(sym, interval="1h", period="720d")
        if df is None:
            print(f"  no data: {sym}")
            continue
        if df.index.tz is not None:
            df = df.tz_localize(None)
        engine = Engine(cfg)
        trades, _ = engine.run(df, sym)
        trade_lists[sym] = trades
        if full_index is None or len(df) > len(full_index):
            full_index = df.index
        print(f"  {sym:<10} {len(trades):>3} trades")

    # ---- Scenario A: full window, isolated per-symbol (reference) ----
    print("\n--- Scenario A: full window, per-symbol independent (reference) ---")
    isolated_total_pnl = 0.0
    for sym, trades in trade_lists.items():
        pnl = sum(t.pnl for t in trades)
        isolated_total_pnl += pnl
        print(f"  {sym:<10} pnl=${pnl:>+9.2f}")
    print(f"  TOTAL pnl (independent books) = ${isolated_total_pnl:+.2f}")

    # ---- Scenario B: shared book with max_concurrent constraint ----
    print("\n--- Scenario B: shared-equity portfolio, max_concurrent=4 ---")
    pcfg = PortfolioConfig(initial_equity=10_000, risk_per_trade=0.01,
                            max_concurrent=4)
    fills, log = replay(trade_lists, pcfg)
    accepted = [f for f in fills if not f.rejected]
    rejected = [f for f in fills if f.rejected]
    print(f"  fills accepted : {len(accepted)}")
    print(f"  fills rejected : {len(rejected)} (max_concurrent hit)")

    if accepted:
        # Build curve
        eq = equity_curve(accepted, pcfg, full_index)
        # Rebuild trade-like list for full_panel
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

        m = full_panel(fake_trades, eq, initial=pcfg.initial_equity, n_trials=1)
        print(f"\n  Final equity: ${eq.iloc[-1]:,.2f}  ({m.net_pct:+.2f}%)")
        print(f"  Trades: {m.trades}  WR: {m.win_rate:.1f}%  PF: {m.profit_factor:.2f}")
        print(f"  AvgR: {m.avg_R:+.2f}  Best/Worst R: {m.best_R:+.2f} / {m.worst_R:+.2f}")
        print(f"  CAGR: {100*m.cagr:.2f}%  Vol: {100*m.annual_vol:.2f}%")
        print(f"  Sharpe: {m.sharpe:+.2f}  Sortino: {m.sortino:+.2f}  Calmar: {m.calmar:+.2f}")
        print(f"  PSR: {m.psr:.2%}  DSR (1 trial): {m.deflated_sharpe:.2%}")
        print(f"  Max DD: {m.max_dd_pct:.2f}%  Avg DD: {m.avg_dd_pct:.2f}%  "
              f"Pain: {m.pain_index_pct:.2f}%")
        print(f"  Skew: {m.skew:+.2f}  Kurt: {m.kurtosis:+.2f}  "
              f"Best/Worst day: {m.best_day_pct:+.2f}% / {m.worst_day_pct:+.2f}%")

        # Persist artifacts
        os.makedirs("backtest/portfolio_artifacts", exist_ok=True)
        eq.to_csv("backtest/portfolio_artifacts/equity_curve.csv")
        with open("backtest/portfolio_artifacts/metrics.json", "w") as f:
            json.dump(m.as_dict(), f, indent=2, default=str)

        rows = [dict(symbol=f.symbol, dir=f.direction,
                     entry_time=f.entry_time, exit_time=f.exit_time,
                     entry=f.entry_price, exit=f.exit_price,
                     pnl=f.pnl, rr=f.rr, equity_after=f.equity_after,
                     concurrent=f.open_concurrent)
                for f in accepted]
        pd.DataFrame(rows).to_csv("backtest/portfolio_artifacts/fills.csv",
                                  index=False)
        print(f"\n  Wrote: backtest/portfolio_artifacts/{{equity_curve.csv,metrics.json,fills.csv}}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
