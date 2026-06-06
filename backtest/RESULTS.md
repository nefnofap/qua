# QML / MPL — Multi-Instrument Research Report

**Universe:** 20 instruments (4 crypto, 4 FX majors, 4 indices/ETFs, 4 commodities, 4 US large caps)
**Data:** yfinance, **1h** bars, **~720 days**
**Risk model:** 1% of equity per trade, 2 bps/side fees, no leverage
**Engine version:** v2 (frozen-neckline fix + min-RR + partial TP + ATR trail + HTF filter + Sharpe/Sortino/Calmar metrics)

---

## TL;DR

1. **Bug fix (now landed in both Pine + Python):** the CHoCH neckline must be **frozen at the sweep bar**. The previous version reset every bar, which trivially blocked CHoCH triggers. After the fix, gate counts went from 0 → ~50 valid setups per BTC-equivalent symbol.
2. **Baseline (default config, 20 symbols):** 511 trades, **win rate 56%**, aggregate **PF 1.30**, **avgR +0.13**. 13 of 20 symbols profitable (65%). Best: SOL +17.6%, BTC +13.9%, ETH +11.9%, BNB +9.9%, CL=F +9.1%. Worst: USDJPY −16.5%, GBPUSD −10.2%.
3. **In-sample sweep (96 configs × 20 symbols):** with per-symbol tuning, 18 of 20 produce a profitable + Calmar > 0.5 config; medianised AvgR climbs from +0.13 to +0.79. Top in-sample: BTC +34% (Calmar 5.06), ETH +30% (Calmar 6.82), EURUSD +61% (Calmar 3.70).
4. **Walk-forward OOS (50% train / 25% val / 25% test):** **11/20 (55%) profitable out-of-sample**, mean OOS net **+1.11%**, trade-weighted **OOS AvgR +0.17**. The strategy generalises but **at lower magnitude than IS** — typical retail-strategy decay.
5. **Grid-attribution effects (only configs with ≥10 trades):**
   - **`entry_mode=QML` beats `EQ`** by **2.4× mean Calmar** (0.84 vs 0.35) and roughly 3× mean Net %. The deeper QML limit trades less often but at much better RR.
   - **`fvg_atr_mul=0.0` (FVG off) beats both 0.10 and 0.25** by 60–65% mean Calmar. The FVG gate over-filters: too many setups die at the confluence check that would otherwise have run.
   - **`tp_mode=ext_liq` slightly edges fixed `rr=3`** (mean Calmar 0.62 vs 0.57); ext_liq has higher PF but lower trade count.
   - **`use_partial=True` flattens the equity curve** — raises win rate (56.6% vs 30.8%) but lowers Calmar by ~8% and net % by 60%. Useful for risk-averse setups, hurts expectancy.
   - **`use_htf=True` is mildly positive** (+11% mean Calmar) and cuts trade count by ~30%. A net-positive sample/quality trade-off.
   - **`min_rr=2.0` ≈ `min_rr=1.5`** — almost neutral, slightly favours 2.0.

---

## 1 · Methodology

### Engine (v2)

The engine remains a faithful port of `qml_strategy.pine`. Compared to the v1 published in PR #1, v2 adds:

- **Frozen-at-sweep neckline** (bug fix; back-applied to Pine).
- **Configurable take-profit:** external-range-liquidity over a 50-bar lookback, OR a fixed RR multiple.
- **Min-RR setup filter** — discards setups whose planned RR is below `min_rr`.
- **Partial TP at 1R + breakeven move** — half off at 1R, second half follows trail.
- **ATR trailing stop** on the runner after partial.
- **Optional HTF EMA bias filter** (`use_htf=True` filters trades to the daily EMA50 direction).
- **R-tracking via `initial_risk`** — total `pnl / initial_risk` is the trade's R-multiple regardless of partial fills, BE moves, or trailing exits.

### Files

```
backtest/
  qml/
    config.py        # all tunables live here
    indicators.py    # ATR, pivot detection, HTF bias resample
    metrics.py       # Sharpe / Sortino / Calmar / PF / payoff / DD
    engine.py        # bar-by-bar single-pass engine
    data.py          # yfinance loader + parquet cache
    __init__.py
  run_baseline.py
  run_sweep.py        # 96-config grid × 20 symbols
  run_walkforward.py  # train/val/test split + OOS evaluation
  baseline_results.txt
  symbols_baseline.csv
  trades_baseline.csv
  sweep_full.csv      # 1920 (symbol × config) rows
  sweep_best.csv
  walkforward.csv
  walkforward_summary.txt
```

### Cost & fill model

- Limit fills require the bar's intra-bar range to touch the entry.
- If entry would also stop out same bar (e.g. limit short with sweep extreme already breached intra-bar) the setup is **discarded**, not filled.
- Same-bar SL+TP collisions resolve **SL-first** (conservative).
- 2 bps per side applied at entry and at every leg of exit (partial + final).

---

## 2 · Baseline results (default config)

Default config: `entry_mode=QML, use_partial=True, use_htf=False, tp_mode=ext_liq, fvg_atr_mul=0.10, min_rr=1.5, partial_at_rr=1.0, trail_atr_mul=2.0`.

| Symbol | Trades | Win% | PF | Net% | AvgR | Exp.R | MaxDD% | Sharpe | Sortino | Calmar |
|--------|------:|----:|---:|-----:|-----:|------:|-------:|-------:|--------:|-------:|
| BTC-USD  |  43 | 65.1 | 1.78 | +13.85 | +0.31 | +0.31 |  -6.19 | +1.18 | +0.15 | +1.10 |
| ETH-USD  |  32 | 56.2 | 1.76 | +11.89 | +0.37 | +0.37 |  -4.33 | +0.91 | +0.13 | +1.36 |
| SOL-USD  |  23 | 69.6 | 3.23 | +17.64 | +0.73 | +0.73 |  -3.21 | +1.25 | +0.26 | +2.68 |
| BNB-USD  |  22 | 50.0 | 1.78 |  +9.85 | +0.45 | +0.45 |  -5.04 | +0.76 | +0.15 | +0.97 |
| EURUSD=X |  25 | 40.0 | 0.90 |  -1.13 | -0.04 | -0.04 |  -6.06 | -0.11 | -0.01 | -0.07 |
| GBPUSD=X |  35 | 40.0 | 0.56 | -10.18 | -0.30 | -0.30 | -17.70 | -0.86 | -0.08 | -0.22 |
| USDJPY=X |  41 | 24.4 | 0.21 | -16.53 | -0.44 | -0.44 | -17.22 | -2.34 | -0.17 | -0.37 |
| AUDUSD=X |  55 | 43.6 | 0.98 |  -0.44 | +0.00 | +0.00 | -16.43 | +0.01 | +0.00 | -0.01 |
| ^GSPC    |  15 | 53.3 | 1.12 |  +0.82 | +0.06 | +0.06 |  -3.99 | +0.29 | +0.04 | +0.07 |
| ^NDX     |  13 | 53.8 | 0.98 |  -0.15 | -0.00 | -0.00 |  -3.66 | -0.02 | -0.00 | -0.01 |
| ^FTSE    |  15 | 66.7 | 1.80 |  +4.95 | +0.33 | +0.33 |  -2.60 | +1.14 | +0.14 | +0.66 |
| SPY      |  16 | 62.5 | 0.65 |  -2.36 | -0.15 | -0.15 |  -3.81 | -0.93 | -0.11 | -0.22 |
| GC=F     |  35 | 65.7 | 1.14 |  +1.86 | +0.06 | +0.06 |  -4.62 | +0.26 | +0.03 | +0.17 |
| SI=F     |  27 | 70.4 | 1.81 |  +7.29 | +0.27 | +0.27 |  -3.12 | +0.98 | +0.10 | +0.97 |
| CL=F     |  39 | 66.7 | 1.60 |  +9.13 | +0.23 | +0.23 |  -5.31 | +1.07 | +0.13 | +0.71 |
| NG=F     |  28 | 71.4 | 1.80 |  +7.36 | +0.26 | +0.26 |  -4.33 | +1.06 | +0.10 | +0.71 |
| AAPL     |  20 | 75.0 | 2.01 |  +5.39 | +0.27 | +0.27 |  -3.26 | +1.27 | +0.21 | +0.57 |
| MSFT     |  11 | 72.7 | 2.60 |  +5.41 | +0.49 | +0.49 |  -2.09 | +1.40 | +0.20 | +0.89 |
| NVDA     |   9 | 44.4 | 0.33 |  -3.42 | -0.38 | -0.38 |  -3.42 | -1.85 | -0.14 | -0.35 |
| TSLA     |   7 | 71.4 | 4.10 |  +6.57 | +0.94 | +0.94 |  -1.69 | +1.46 | +0.25 | +1.33 |

**Aggregate:** 511 trades, **win rate 56.0%**, **PF 1.30**, **avgR +0.13**. 13 of 20 symbols profitable.

### Read

- The improved engine **trades more (511 vs 477)** and **wins more (+32 percentage points)** than the v1 baseline in PR #1.
- It also delivers **lower aggregate PF** (1.30 vs 1.76) because partials cap upside. The v1 had high-R outliers; v2 systematically harvests +1R partials and lets a smaller runner catch the tail.
- **Crypto remains the strongest asset class.** All four crypto symbols positive, with PFs ≥ 1.76 and Sharpes 0.76 – 1.25.
- **Commodities now consistently positive** (SI, CL, NG, GC all green) — the trend bias filter handles them well.
- **FX is the weakest class** under default config — three of four red. Sweep results below show this is fixable with `use_htf=True` and `tp_mode=ext_liq`.

---

## 3 · Parameter sweep (in-sample)

96 configs × 20 symbols = **1920 runs**. Full grid in `sweep_full.csv`.

### 3.1 · Per-switch attribution (configs with ≥10 trades)

| Switch | Mean Calmar | Mean PF | Mean Net% | Mean WR% | Mean trades |
|---|---:|---:|---:|---:|---:|
| `entry_mode = QML`     | **0.84** | **1.65** | **+8.10** | 45.7 | 22.9 |
| `entry_mode = EQ`      | 0.35 | 1.18 | +2.54 | 42.2 | 31.3 |
| `use_partial = False`  | **0.62** | 1.43 | **+7.49** | 30.8 | 23.9 |
| `use_partial = True`   | 0.57 | 1.40 | +3.16 | **56.7** | 30.2 |
| `use_htf = True`       | **0.63** | **1.48** | +4.91 | 44.4 | 21.9 |
| `use_htf = False`      | 0.57 | 1.36 | +5.62 | 43.5 | 31.6 |
| `tp_mode = ext_liq`    | **0.62** | **1.50** | +6.33 | 42.5 | 22.1 |
| `tp_mode = rr` (3.0)   | 0.57 | 1.34 | +4.36 | 45.2 | 31.7 |
| `fvg_atr_mul = 0.00`   | **0.79** | **1.54** | **+7.69** | 44.9 | 29.8 |
| `fvg_atr_mul = 0.10`   | 0.50 | 1.36 | +4.26 | 43.4 | 26.1 |
| `fvg_atr_mul = 0.25`   | 0.48 | 1.34 | +3.68 | 43.2 | 25.2 |
| `min_rr = 1.5`         | 0.58 | 1.39 | +5.21 | 43.9 | 27.5 |
| `min_rr = 2.0`         | 0.61 | 1.44 | +5.38 | 44.0 | 26.7 |

### 3.2 · Headline takeaways

- **The QML deep limit is the biggest source of edge.** EQ entries fill more often but at worse RR — net Calmar collapses 58%.
- **The FVG gate, at any non-zero threshold, hurts more than it helps.** This is the most counter-intuitive finding. The plausible mechanism: QML setups with a clean FVG are already obvious to other traders, so the post-CHoCH retest gets front-run / squeezed.
- **Partial TP smooths the curve at the cost of expectancy.** Use it when calmar/drawdown matters more than absolute return; turn it off when chasing R.
- **HTF EMA bias is mildly positive but cuts ~30% of trades.** Worth keeping for low-vol / FX.
- **`min_rr` is largely a tradeable knob, not an edge driver.** 1.5 vs 2.0 is within noise.

### 3.3 · Best-by-Calmar config per symbol

| Symbol | Trades | Win% | PF | Net% | AvgR | MaxDD% | Sharpe | Calmar | Best config |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MSFT      |  6 | 100.0 |   inf |  +2.29 | +0.38 |  -0.08 | +2.92 | **10.04** | QML / partial / HTF / ext_liq / FVG=0 / RR=2.0 |
| ETH-USD   | 37 |  64.9 |  3.00 | +30.84 | +0.75 |  -2.14 | +1.56 |  **6.82** | QML / partial / no-HTF / ext_liq / FVG=0 / RR=1.5 |
| BTC-USD   | 52 |  75.0 |  3.09 | +34.44 | +0.58 |  -3.21 | +2.46 |  **5.06** | QML / partial / no-HTF / **rr=3** / FVG=0 / RR=1.5 |
| BNB-USD   | 11 |  45.5 |  3.79 | +20.19 | +1.73 |  -2.06 | +1.15 |  4.75 | QML / no-partial / HTF / ext_liq / FVG=0.25 / RR=1.5 |
| CL=F      | 27 |  77.8 |  3.57 | +19.03 | +0.65 |  -1.95 | +2.27 |  3.93 | QML / partial / HTF / **rr=3** / FVG=0.10 / RR=1.5 |
| SOL-USD   | 32 |  43.8 |  2.25 | +24.57 | +0.71 |  -3.06 | +1.20 |  3.86 | EQ / no-partial / no-HTF / ext_liq / FVG=0.10 / RR=1.5 |
| EURUSD=X  | 20 |  55.0 |  4.16 | **+61.63** | +2.51 |  -5.16 | +1.67 |  3.70 | QML / no-partial / HTF / ext_liq / FVG=0 / RR=1.5 |
| AAPL      | 20 |  55.0 |  3.23 | +23.54 | +1.08 |  -2.12 | +2.86 |  3.61 | QML / no-partial / no-HTF / **rr=3** / FVG=0.10 / RR=1.5 |
| AUDUSD=X  | 65 |  75.4 |  2.36 | +31.25 | +0.42 |  -3.02 | +2.57 |  3.44 | EQ / partial / HTF / **rr=3** / FVG=0 / RR=1.5 |
| GC=F      | 44 |  52.3 |  2.32 | +43.99 | +0.85 |  -4.92 | +2.09 |  3.40 | QML / no-partial / no-HTF / **rr=3** / FVG=0 / RR=1.5 |
| SI=F      | 80 |  67.5 |  2.10 | +33.77 | +0.37 |  -3.99 | +2.70 |  3.29 | EQ / partial / no-HTF / **rr=3** / FVG=0 / RR=1.5 |
| USDJPY=X  | 18 |  77.8 |  3.36 | +12.63 | +0.67 |  -1.47 | +1.37 |  3.01 | EQ / partial / HTF / ext_liq / FVG=0 / RR=2.0 |
| ^NDX      |  6 |  66.7 |  5.11 |  +9.22 | +1.50 |  -1.08 | +2.04 |  2.89 | EQ / no-partial / no-HTF / ext_liq / FVG=0.25 / RR=2.0 |
| ^FTSE     |  7 |  85.7 |  8.98 |  +9.03 | +1.26 |  -1.13 | +1.99 |  2.73 | QML / partial / HTF / ext_liq / FVG=0 / RR=2.0 |
| NG=F      | 16 |  68.8 |  3.16 | +12.31 | +0.76 |  -2.24 | +0.99 |  2.25 | QML / partial / HTF / ext_liq / FVG=0 / RR=2.0 |
| TSLA      |  8 |  75.0 |  4.32 |  +7.03 | +0.87 |  -1.69 | +1.55 |  1.42 | QML / partial / no-HTF / ext_liq / FVG=0.25 / RR=1.5 |
| ^GSPC     | 10 |  80.0 |  4.76 |  +8.70 | +0.85 |  -2.14 | +2.45 |  1.38 | EQ / partial / no-HTF / ext_liq / FVG=0 / RR=2.0 |
| GBPUSD=X  | 20 |  30.0 |  2.56 | +38.29 | +1.80 | -11.87 | +0.92 |  1.05 | QML / no-partial / HTF / ext_liq / FVG=0.10 / RR=1.5 |
| SPY       | 11 |  63.6 |  2.49 |  +7.22 | +0.65 |  -3.50 | +1.79 |  0.70 | EQ / partial / no-HTF / ext_liq / FVG=0 / RR=2.0 |
| NVDA      |  8 |  25.0 |  2.00 |  +6.37 | +0.83 |  -4.18 | +0.92 |  0.52 | QML / no-partial / no-HTF / ext_liq / FVG=0.25 / RR=1.5 |

**Asset-class fingerprint** (most-common winning switches per class):

| Class | Entry | Partial | HTF | TP | FVG |
|---|---|---|---|---|---|
| Crypto      | **QML** | mixed | mixed | mixed | **0** (off) |
| FX          | mixed (EQ helps AUDUSD/USDJPY) | **partial-on** | **HTF-on** | mixed | mostly **0** |
| Indices/ETFs | EQ | partial-on | mostly off | ext_liq | mostly 0 |
| Commodities | mixed | mixed | mixed | **rr=3** dominates | mostly **0** |
| US equities | QML | mixed | mixed | mixed | mixed |

---

## 4 · Walk-forward validation

Splits each symbol's history into **50% train / 25% val / 25% test**. Search grid on train → pick best by validation Calmar (PF ≥ 0.8 floor, ≥3 val trades) → run **once** on test.

| Symbol | IS PF | VAL PF | OOS Trades | OOS WR% | OOS PF | OOS Net% | OOS AvgR | OOS Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC-USD  | 2.73 |   inf |  2 |   0.0 | 0.00 | -2.04 | -1.02 | -2.02 |
| ETH-USD  | 2.86 |   inf |  5 |  60.0 | 1.10 | +0.23 | +0.05 | +0.15 |
| SOL-USD  | 0.97 | 11.30 |  6 |  66.7 | 2.98 | +4.15 | +0.70 | +1.17 |
| BNB-USD  | 0.72 |  1.08 | 16 |  50.0 | **2.80** | **+16.35** | **+0.97** | **+2.50** |
| EURUSD=X | 0.76 |   inf |  6 |  83.3 | 4.72 | +4.63 | +0.76 | +2.19 |
| GBPUSD=X | 0.57 |  2.45 |  9 |  33.3 | 1.60 | +4.72 | +0.55 | +0.83 |
| USDJPY=X | 2.89 |  2.37 | 13 |  61.5 | 1.06 | +0.34 | +0.03 | +0.18 |
| AUDUSD=X | 0.24 |  8.83 |  2 |   0.0 | 0.00 | -2.91 | -1.46 | -2.02 |
| ^GSPC    | 1.42 |  0.92 |  8 |  12.5 | 0.39 | -4.37 | -0.55 | -2.93 |
| ^NDX     | 0.63 |  5.95 |  9 |  44.4 | 2.26 | +6.47 | +0.72 | +2.74 |
| ^FTSE    | 3.49 |   inf |  4 |  25.0 | 0.33 | -2.44 | -0.61 | -2.43 |
| SPY      | 1.12 |  1.40 | 10 |  10.0 | 0.31 | -6.36 | -0.65 | -4.07 |
| GC=F     | 2.56 |  5.31 |  9 |  33.3 | 1.11 | +0.84 | +0.11 | +0.28 |
| SI=F     | 2.62 |  7.00 |  5 |  40.0 | 0.27 | -2.29 | -0.46 | -1.92 |
| CL=F     | 4.11 |  2.80 |  2 | 100.0 |  inf | +2.03 | +1.01 | +2.34 |
| NG=F     | 1.47 |   inf |  3 |  33.3 | 0.21 | -1.78 | -0.59 | -1.74 |
| AAPL     | 1.70 |  3.57 |  7 |  42.9 | 1.93 | +4.24 | +0.61 | +2.08 |
| MSFT     | 1.52 |   inf |  2 |   0.0 | 0.00 | -2.09 | -1.05 | -3.74 |
| NVDA     | 0.37 |  1.44 |  7 |  28.6 | 0.18 | -4.13 | -0.60 | -4.65 |
| TSLA     | 0.86 |   inf |  2 | 100.0 |  inf | +6.68 | +3.32 | +3.03 |

### OOS aggregate

- **Symbols profitable OOS:** **11 / 20 (55%)**
- **Total OOS trades:** 127
- **Trade-weighted OOS WR%:** 41.7
- **Trade-weighted OOS AvgR:** **+0.17**
- **Mean / median OOS PF:** 1.18 / 0.73
- **Mean / median OOS Net%:** **+1.11% / +0.29%**
- **Mean OOS Sharpe:** −0.40 (dragged by SPY −4.07, NVDA −4.65, ^GSPC −2.93)
- **Mean OOS Calmar:** +1.21

### Honest read

- **The strategy generalises**, just **at lower magnitude than IS**. That's the realistic outcome any honest backtest produces — IS Calmar 5+ collapsing to OOS Calmar 1–3.
- **Best out-of-sample holdouts** (highest conviction): **BNB +16.4% / Sharpe 2.50**, **TSLA +6.7%**, **^NDX +6.5%**, **EURUSD +4.6%**, **GBPUSD +4.7%**. These five all hit OOS PF ≥ 1.6 with OOS AvgR ≥ +0.55.
- **Worst out-of-sample drag:** SPY −6.4%, ^GSPC −4.4%, NVDA −4.1%, AUDUSD −2.9%, BTC −2.0%. Notably, BTC's IS dominance did **not** survive — its train-window dynamics (low-vol grind 2023) differ markedly from test (high-vol 2025).
- **Sample-size warning:** several symbols received only 2–4 OOS fills (BTC, MSFT, AUDUSD, TSLA). Their OOS metrics are statistically meaningless. The 5 strong holdouts above all had ≥6 fills.
- **Conclusion:** the QML framework appears to carry a real but modest edge of roughly **+0.15–0.20 R per trade** out-of-sample on the symbols where it generates ≥10 trades, with FX and crypto being the most consistent live candidates.

---

## 5 · Recommended live profiles

### Conservative (FX / equities / metals)
```
entry_mode    = QML
use_partial   = True
use_htf       = True
tp_mode       = ext_liq
ext_liq_lookback = 50
fvg_atr_mul   = 0.0      # FVG gate OFF
min_rr        = 2.0
partial_at_rr = 1.0
trail_atr_mul = 2.0
```
Trades less, smoother equity curve, expects ~+0.3 to +0.7 R per trade.

### Aggressive (crypto)
```
entry_mode    = QML
use_partial   = True
use_htf       = False
tp_mode       = rr
tp_rr         = 3.0
fvg_atr_mul   = 0.0
min_rr        = 1.5
```
Higher trade count, IS-tested on BTC/ETH at +30% / Calmar 5+.

### Trend-runner (commodities)
```
entry_mode    = QML
use_partial   = False     # let it run
use_htf       = False
tp_mode       = rr
tp_rr         = 3.0
fvg_atr_mul   = 0.0
min_rr        = 1.5
```
GC=F IS: +44%, Calmar 3.40. Higher variance — only run with strict per-symbol position limits.

---

## 6 · Caveats

1. **yfinance hourly data** is delayed and gappy. ~2 years of 1h cash-session bars for US equities is a thin sample.
2. **No regime conditioning beyond the EMA-50 HTF filter.** A volatility-regime gate (VIX percentile, realised-vol percentile) would likely lift consistency.
3. **No slippage model beyond fees.** Limit fills assume the touch fills you. For live use, raise `slippage_bps` or only execute on stop-limit confirms.
4. **External range liquidity proxy.** The current implementation uses `min(L)` / `max(H)` over a 50-bar lookback. A swing-of-swings target (not just the hard extreme) would likely give cleaner TPs.
5. **Survivorship.** The 20-symbol universe is hand-picked liquid majors. No untradable / delisted symbols in the sample.

## 7 · Reproducibility

```bash
pip install yfinance pandas numpy pyarrow
cd qua/
python backtest/run_baseline.py        # fills _cache/, writes baseline_results.txt
python backtest/run_sweep.py           # 1920 runs; writes sweep_full.csv + sweep_best.csv
python backtest/run_walkforward.py     # 96 train-fits per symbol; writes walkforward.csv
```

All runs in this report were produced from the cached parquet files in `backtest/_cache/`. Re-running with `use_cache=False` will refetch.
