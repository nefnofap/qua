"""Portfolio replay engine for the curated multi-instrument deployment.

Takes per-symbol trade lists produced by Engine.run() and replays them through
a single shared-equity book with a max_concurrent constraint. R-multiples are
rescaled per fill so each trade still risks `risk_per_trade` of the *current*
shared equity.

This is intentionally a separate module from `engine.py` so that:
  - Per-symbol engines remain memoryless of each other
  - Shared-equity sizing happens at one canonical place
  - We can run "what-if" portfolios over historical fills without re-simulating
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .engine import Trade


@dataclass
class PortfolioConfig:
    initial_equity: float = 10_000.0
    risk_per_trade: float = 0.01
    max_concurrent: int = 4
    fee_bps: float = 2.0


@dataclass
class PortfolioFill:
    symbol: str
    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    initial_sl: float
    tp: float
    qty: float
    pnl: float
    rr: float                   # signed R-multiple of this trade
    equity_after: float
    open_concurrent: int
    rejected: bool = False      # rejected because max_concurrent hit


def replay(
    trade_lists: dict[str, list[Trade]],
    cfg: PortfolioConfig,
) -> tuple[list[PortfolioFill], pd.DataFrame]:
    """Replay per-symbol trade events through a shared book.

    Args:
        trade_lists: {symbol: [Trade]} from Engine.run() per symbol
        cfg: portfolio config

    Returns:
        fills: list of PortfolioFill records (one per accepted trade + rejects)
        events: timestamp-indexed event log with running equity
    """
    # Flatten and order all trade events
    rows: list[dict] = []
    for sym, tlist in trade_lists.items():
        for t in tlist:
            if t.entry_time is None or t.exit_time is None:
                continue
            rows.append(dict(
                kind="OPEN",
                ts=t.entry_time,
                symbol=sym,
                trade=t,
            ))
            rows.append(dict(
                kind="CLOSE",
                ts=t.exit_time,
                symbol=sym,
                trade=t,
            ))
    if not rows:
        return [], pd.DataFrame()

    events = pd.DataFrame(rows).sort_values(["ts", "kind"], ascending=[True, False])
    # CLOSE before OPEN at same timestamp so we free a slot first
    events = events.sort_values(["ts"]).reset_index(drop=True)
    events["kind_rank"] = events["kind"].map({"CLOSE": 0, "OPEN": 1})
    events = events.sort_values(["ts", "kind_rank"]).reset_index(drop=True)

    equity = cfg.initial_equity
    open_trades: dict[str, dict] = {}      # sym -> {trade, qty, ...}
    fills: list[PortfolioFill] = []
    log_rows: list[dict] = []

    for _, ev in events.iterrows():
        sym = ev["symbol"]
        t: Trade = ev["trade"]
        ts = ev["ts"]

        if ev["kind"] == "OPEN":
            # Already open on this symbol? engine prevents pyramiding per-symbol
            if sym in open_trades:
                continue
            if len(open_trades) >= cfg.max_concurrent:
                # Rejected — log it but keep going
                fills.append(PortfolioFill(
                    symbol=sym, direction=t.direction,
                    entry_time=ts, exit_time=ts,
                    entry_price=t.entry_price, exit_price=t.entry_price,
                    initial_sl=t.initial_sl, tp=t.tp,
                    qty=0.0, pnl=0.0, rr=0.0,
                    equity_after=equity,
                    open_concurrent=len(open_trades),
                    rejected=True,
                ))
                continue
            risk_per_unit = abs(t.entry_price - t.initial_sl)
            if risk_per_unit <= 0:
                continue
            qty = (equity * cfg.risk_per_trade) / risk_per_unit
            open_trades[sym] = dict(trade=t, qty=qty, entry_eq=equity)
            log_rows.append(dict(
                ts=ts, event="OPEN", symbol=sym, equity=equity,
                open_concurrent=len(open_trades),
            ))

        else:  # CLOSE
            if sym not in open_trades:
                continue
            o = open_trades.pop(sym)
            qty = o["qty"]
            # Re-derive PnL from the engine's plan: use actual entry/exit prices
            # and apply the same partial+trail behaviour by rescaling the
            # original Trade.pnl in proportion to the qty we sized.
            orig_qty = t.qty if t.qty > 0 else 1.0
            scale = qty / orig_qty if orig_qty > 0 else 0
            pnl = t.pnl * scale + (
                t.partial_pnl * scale if hasattr(t, "partial_pnl") else 0
            ) * 0  # partial already in t.pnl
            # Actually `Trade.pnl` already includes partial leg; just rescale
            pnl = t.pnl * (qty / orig_qty) if orig_qty > 0 else 0.0
            rr = pnl / (cfg.risk_per_trade * o["entry_eq"]) if o["entry_eq"] > 0 else 0
            equity += pnl
            fills.append(PortfolioFill(
                symbol=sym, direction=t.direction,
                entry_time=t.entry_time, exit_time=t.exit_time,
                entry_price=t.entry_price, exit_price=t.exit_price,
                initial_sl=t.initial_sl, tp=t.tp,
                qty=qty, pnl=pnl, rr=rr,
                equity_after=equity,
                open_concurrent=len(open_trades),
            ))
            log_rows.append(dict(
                ts=ts, event="CLOSE", symbol=sym, equity=equity,
                open_concurrent=len(open_trades),
            ))

    return fills, pd.DataFrame(log_rows)


def equity_curve(
    fills: list[PortfolioFill],
    cfg: PortfolioConfig,
    bar_index: pd.DatetimeIndex,
) -> pd.Series:
    """Build a step equity curve at `bar_index` resolution from accepted fills."""
    eq = pd.Series(cfg.initial_equity, index=bar_index, dtype=float)
    if not fills:
        return eq
    # Add each accepted fill's PnL at its exit_time, then forward-fill
    for f in fills:
        if f.rejected or f.qty == 0:
            continue
        try:
            mask = eq.index >= f.exit_time
            eq.loc[mask] += f.pnl
        except Exception:
            pass
    return eq
