# QML / MPL Institutional Strategy

A Pine Script v6 TradingView **strategy** that codes the *Quasimodo Level (QML)*
+ *Maximum Pain Level (MPL)* institutional framework: it locates a final
liquidity sweep at the end of a trend, confirms a Change of Character (CHoCH),
and trades the retest of a high-confluence Point of Interest (POI).

> File: [`qml_strategy.pine`](./qml_strategy.pine)

---

## 1. Strategy logic

The script walks through five mechanical stages, each of which must succeed for
a setup to arm:

### Stage 1 — Market structure & trend bias

- Confirmed swing pivots are detected with `ta.pivothigh / pivotlow`
  (configurable `left` / `right`).
- A **Break of Structure (BOS)** is registered when `close` crosses the most
  recent confirmed swing extreme. Bullish BOS sets `trendBias = +1`; bearish
  BOS sets it to `-1`.
- The strategy only looks for shorts in `trendBias = +1` (so it can fade the
  exhaustion of an uptrend), and only longs in `trendBias = -1` — this matches
  the QML model where the pattern terminates an existing trend.

### Stage 2 — Sign of Weakness (SoW) filter

- For every bar a wick-to-range ratio is computed:
  `(upper_wick + lower_wick) / range`.
- A rolling SMA of that ratio over `sowBars` must exceed `sowWick`
  (default 0.55 over 5 bars). This captures a cluster of long-wicked
  candles — buyers/sellers absorbing while liquidity accumulates.
- Toggle off via the **Require Sign of Weakness** input.

### Stage 3 — Final liquidity sweep

- **Sweep up** (precondition for shorts): `high > previous swing high` while
  `close < previous swing high` — i.e. the bar pierces and rejects.
- **Sweep down** (precondition for longs): mirror.
- The bar's extreme is stored as the **trapped extreme** used later for SL.

### Stage 4 — QML level + CHoCH

- The **QML level** is the swing high (shorts) or swing low (longs)
  *immediately before* the sweep. That is the line whose break confirmed the
  trap, and the level price will return to.
- The **neckline** is the lowest low (shorts) / highest high (longs) printed
  between the QML pivot and the sweep bar. A close beyond that neckline is
  the **Change of Character** confirmation — the structural shift that arms
  the trade.

### Stage 5 — Confluence

Two POI confluences are evaluated at the moment CHoCH triggers:

- **Order Block** — the last opposite-color candle prior to the CHoCH break
  (a bullish candle for shorts; a bearish candle for longs). Its high/low
  define the POI box.
- **Fair Value Gap** — a 3-bar inefficiency (`high[1] < low[3]` for bearish,
  `low[1] > high[3]` for bullish), required to be at least
  `fvgAtrMul * ATR(14)` wide. The FVG must overlap the OB. Toggle via
  **Require FVG confluence**.

If you also enable the **HTF EMA bias** filter, only setups aligned with the
higher-timeframe EMA direction are accepted.

---

## 2. Execution model

| Component | Logic |
|-----------|-------|
| Entry mode `QML` | Limit order at the QML level itself. |
| Entry mode `Equilibrium (50% OB / MPL)` | Limit at `(OB.high + OB.low) / 2` — a tighter, MPL-style refined entry. |
| Stop loss | Beyond the sweep extreme, plus `slAtrMul * ATR(14)` buffer. |
| Take profit | Most recent major opposite swing — the *external range liquidity*. |
| Zone TTL | If price hasn't filled in `zoneTTL` bars, the setup is auto-cancelled. |
| Break-even | When unrealised PnL reaches `beRR * initial_risk`, the stop is moved to entry. |
| Cancel | Pending limits are cancelled the moment the zone disarms. |

---

## 3. Inputs

| Group | Input | Purpose |
|-------|-------|---------|
| Market Structure | `Pivot left / right bars` | Sensitivity of swing detection. |
| Market Structure | `BOS lookback` | Reserved lookback ceiling for structure walks. |
| Sign of Weakness | `Require SoW` / `Bars` / `Min wick ratio` | Pre-sweep exhaustion filter. |
| FVG | `Require FVG`, `Min FVG size (xATR)` | Inefficiency confluence. |
| Entry & Risk | `Entry Mode` | `QML` or `Equilibrium (50% OB / MPL)`. |
| Entry & Risk | `SL buffer (xATR)` | Extra buffer beyond sweep extreme. |
| Entry & Risk | `Move SL to BE at RR` | RR multiple that triggers BE. `0` disables. |
| Entry & Risk | `Zone validity (bars)` | Auto-cancel TTL. |
| HTF Filter | `Filter with HTF EMA bias`, `HTF timeframe`, `EMA length` | Optional bias gate. |
| Visuals | `Draw POI / FVG / labels` | Toggle drawings. |

---

## 4. Visual output

- Lime / red dots — confirmed last swing extremes for the active bias.
- `BOS` labels — green (bullish) / red (bearish).
- `SWEEP` labels (orange) — final liquidity grab bars.
- `CHoCH` labels (fuchsia) — structural shift confirmations.
- Red box — short POI (Order Block aligned with the QML).
- Green box — long POI.
- Maroon / teal boxes — bearish / bullish FVGs.
- Aqua / red / lime line breaks — entry / SL / TP for the currently armed
  setup.

---

## 5. Alerts

Two `alertcondition()` hooks are registered:

- **QML Short Setup** — fires when a short CHoCH + FVG confluence triggers.
- **QML Long Setup** — fires when a long CHoCH + FVG confluence triggers.

Wire them up in TradingView's **Alerts → Create Alert** dialog.

---

## 6. Usage

1. Open TradingView → **Pine Editor**.
2. Paste the contents of `qml_strategy.pine`.
3. Click **Add to Chart**.
4. Tune `Pivot left/right`, `SoW`, and `FVG` inputs to your asset/timeframe.
   - Lower TFs (1–15m) usually need smaller pivots (3/3) and a tighter
     `Min FVG size` (~0.05 ATR).
   - Swing TFs (1H–4H) work well with the defaults (5/5, 0.10 ATR).
5. Validate on the **Strategy Tester** tab before going live.

---

## 7. Notes & limitations

- Pivots are confirmed `pivRight` bars *after* the fact, so all signals carry
  that intrinsic delay — the script never repaints completed signals, but the
  CHoCH / sweep is only knowable once the right side of the pivot is sealed.
- The "external range liquidity" target uses the 4th-most-recent stored
  swing as a pragmatic proxy. For fully discretionary targeting, replace
  `f_extLiqLow` / `f_extLiqHigh` with your own swing-of-swings logic.
- Order Block detection walks back up to 30 bars looking for the last
  opposite-color candle; you can tighten or widen that window inside
  `f_findOB_short` / `f_findOB_long`.
- All chained conditionals are written with `if / else if` blocks — Pine v6
  multi-line ternary chains are unreliable.

---

## 8. Disclaimer

This script is for educational and research purposes only. It is not financial
advice. Backtest, forward-test on demo, and size positions responsibly before
trading any strategy live.
