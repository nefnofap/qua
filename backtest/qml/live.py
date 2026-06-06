"""Live signal generator for the QML strategy.

Re-uses the same `Engine` that powers the backtest, then inspects state at the
last bar to emit one of three signal types:

  - ARMED : a setup is currently armed on the most recent bar but unfilled.
  - ENTRY : a fill happened on a bar within the cutoff window.
  - EXIT  : a trade closed (TP/SL) on a bar within the cutoff window.

Signals go to stdout (always) and optionally to a webhook URL via JSON POST.
The webhook payload mirrors the dataclass fields so any downstream system
(Discord, Slack incoming-webhook, n8n, custom service) can format it.

Design notes
------------
- Live and backtest produce bit-exact behaviour because we run the SAME engine
  on the same bars. To detect "armed but not filled" we use the engine's
  `last_armed_short / last_armed_long` snapshot (set inside `Engine.run`).
- We always operate on closed bars: the caller chooses how recent the cutoff
  is via `--lookback-hours`. Idempotency (dedup by symbol+type+bar_time) is
  the caller's responsibility, e.g. via a cron + state file.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from typing import Optional
from urllib import request as urlrequest

import pandas as pd

from .config import Config
from .data import fetch
from .engine import Engine


# =============================================================================
# Signal payload
# =============================================================================
@dataclass
class Signal:
    symbol: str
    timeframe: str
    bar_time: str
    signal_type: str             # "ARMED" | "ENTRY" | "EXIT"
    direction: str               # "long" | "short"
    entry: Optional[float] = None
    sl: Optional[float] = None
    tp: Optional[float] = None
    planned_rr: Optional[float] = None
    fill_price: Optional[float] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl: Optional[float] = None
    rr: Optional[float] = None
    config_tag: str = ""
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str, indent=2)


# =============================================================================
# Generator
# =============================================================================
class LiveSignalGenerator:
    def __init__(
        self,
        cfg: Config,
        symbols: list[str],
        timeframe: str = "1h",
        period: str = "60d",
        webhook_url: Optional[str] = None,
        config_tag: str = "default",
    ):
        self.cfg = cfg
        self.symbols = symbols
        self.timeframe = timeframe
        self.period = period
        self.webhook_url = webhook_url
        self.config_tag = config_tag

    def _post(self, sig: Signal) -> None:
        if not self.webhook_url:
            return
        try:
            body = sig.to_json().encode("utf-8")
            req = urlrequest.Request(
                self.webhook_url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlrequest.urlopen(req, timeout=10) as resp:
                _ = resp.read()
        except Exception as e:
            print(f"[live] webhook error: {e}", file=sys.stderr)

    def _emit(self, sig: Signal) -> Signal:
        print(sig.to_json())
        self._post(sig)
        return sig

    def scan_symbol(
        self, symbol: str, since: Optional[pd.Timestamp] = None,
    ) -> list[Signal]:
        """Scan one symbol; emit signals for events on or after `since`."""
        df = fetch(
            symbol, interval=self.timeframe, period=self.period, use_cache=False,
        )
        if df is None or len(df) < 200:
            print(f"[live] {symbol}: insufficient data", file=sys.stderr)
            return []

        # Strip timezone info to match `since` if needed.
        if df.index.tz is not None:
            df = df.tz_localize(None)

        engine = Engine(self.cfg)
        trades, _curve = engine.run(df, symbol)

        cutoff = since if since is not None else df.index[-1]
        emitted: list[Signal] = []

        # ENTRY + EXIT events from trades within cutoff window.
        for t in trades:
            if t.entry_time is not None and t.entry_time >= cutoff:
                emitted.append(self._emit(Signal(
                    symbol=symbol,
                    timeframe=self.timeframe,
                    bar_time=t.entry_time.isoformat(),
                    signal_type="ENTRY",
                    direction="long" if t.direction > 0 else "short",
                    entry=t.entry_price,
                    fill_price=t.entry_price,
                    sl=t.initial_sl,
                    tp=t.tp,
                    config_tag=self.config_tag,
                )))
            if t.exit_time is not None and t.exit_time >= cutoff:
                emitted.append(self._emit(Signal(
                    symbol=symbol,
                    timeframe=self.timeframe,
                    bar_time=t.exit_time.isoformat(),
                    signal_type="EXIT",
                    direction="long" if t.direction > 0 else "short",
                    entry=t.entry_price,
                    sl=t.sl,
                    tp=t.tp,
                    exit_price=t.exit_price,
                    exit_reason=t.exit_reason,
                    pnl=t.pnl,
                    rr=t.rr,
                    config_tag=self.config_tag,
                )))

        # ARMED: read engine's snapshot of currently-armed setups.
        last_bar = engine.last_bar_time
        if last_bar is not None and last_bar >= cutoff:
            for armed, direction in (
                (engine.last_armed_short, "short"),
                (engine.last_armed_long, "long"),
            ):
                if armed is None:
                    continue
                emitted.append(self._emit(Signal(
                    symbol=symbol,
                    timeframe=self.timeframe,
                    bar_time=last_bar.isoformat(),
                    signal_type="ARMED",
                    direction=direction,
                    entry=armed.entry,
                    sl=armed.sl,
                    tp=armed.tp,
                    planned_rr=armed.planned_rr,
                    config_tag=self.config_tag,
                    notes="setup armed but not yet filled",
                )))

        return emitted


# =============================================================================
# Profiles (mirrors RESULTS.md recommendations + v3 defaults)
# =============================================================================
def profile(name: str) -> Config:
    if name == "conservative":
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
    if name == "aggressive":
        return Config(
            entry_mode="QML",
            use_partial=True,
            use_htf=False,
            tp_mode="rr",
            tp_rr=3.0,
            fvg_atr_mul=0.0,
            use_fvg=False,
            min_rr=1.5,
        )
    if name == "trend_runner":
        return Config(
            entry_mode="QML",
            use_partial=False,
            use_htf=False,
            tp_mode="rr",
            tp_rr=3.0,
            fvg_atr_mul=0.0,
            use_fvg=False,
            min_rr=1.5,
        )
    raise ValueError(f"unknown profile: {name}")


# =============================================================================
# CLI
# =============================================================================
def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="QML live signal generator (re-uses the backtest engine).",
    )
    parser.add_argument("--symbols", nargs="+", required=True,
                        help="e.g. BTC-USD ETH-USD EURUSD=X")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--period", default="60d")
    parser.add_argument("--webhook", default=None,
                        help="optional webhook URL to POST JSON signals to")
    parser.add_argument("--profile", default="conservative",
                        choices=["conservative", "aggressive", "trend_runner"])
    parser.add_argument("--lookback-hours", type=int, default=2,
                        help="emit signals from bars within this many hours of now")
    args = parser.parse_args()

    cfg = profile(args.profile)
    gen = LiveSignalGenerator(
        cfg=cfg,
        symbols=args.symbols,
        timeframe=args.timeframe,
        period=args.period,
        webhook_url=args.webhook,
        config_tag=args.profile,
    )
    cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(
        hours=args.lookback_hours,
    )
    print(f"[live] cutoff={cutoff} profile={args.profile}", file=sys.stderr)
    total = 0
    for sym in args.symbols:
        emitted = gen.scan_symbol(sym, since=cutoff)
        total += len(emitted)
        print(f"[live] {sym}: {len(emitted)} signals", file=sys.stderr)
    print(f"[live] total signals emitted: {total}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
