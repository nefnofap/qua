# QML Strategy — Multi-Instrument Backtest

A Python port of `qml_strategy.pine` used to validate the framework across
20 instruments. The Python engine implements the same five gates as the Pine
script (BOS / SoW / sweep / CHoCH / OB+FVG confluence), the same entry modes
(QML or 50% Equilibrium / MPL), the same SL/TP logic, and break-even at
configurable RR.

## Layout

| File | Purpose |
|------|---------|
| `qml_backtest.py` | Strategy engine + 20-symbol driver. |
| `diagnose.py`    | Per-gate counter for tuning. |
| `results.txt`    | Captured stdout from the latest run. |
| `trades.csv`     | Raw trade log (477 fills in the latest run). |

## Run

```bash
pip install yfinance pandas numpy
python backtest/qml_backtest.py
```

Hourly bars, ~720 days of history, 1% of equity risked per trade,
2 bps round-trip fee, no leverage, default config matching the Pine script.

## Universe (20)

| Class | Symbols |
|-------|---------|
| Crypto | BTC-USD, ETH-USD, SOL-USD, BNB-USD |
| FX     | EURUSD=X, GBPUSD=X, USDJPY=X, AUDUSD=X |
| Index/ETF | ^GSPC, ^NDX, ^FTSE, SPY |
| Commodities | GC=F, SI=F, CL=F, NG=F |
| US Equity | AAPL, MSFT, NVDA, TSLA |

## Latest results (1h, ~720 days)

```
Symbol       Bars  Trades   Win%     PF     Net%   AvgR   MaxDD%
BTC-USD     17244      38   42.1   4.68   +57.52  +1.24    -3.21
ETH-USD     17241      32   37.5   2.23   +19.47  +0.58    -4.41
SOL-USD     17243      21   38.1   5.95   +41.17  +1.76    -6.63
BNB-USD     17244      21   19.0   0.76    -2.94  -0.13    -6.03
EURUSD=X    17001      20   25.0   2.45   +25.93  +1.30    -7.72
GBPUSD=X    17003      29   24.1   1.53   +14.70  +0.54    -7.79
USDJPY=X    16904      43   23.3   0.96    -1.08  -0.01   -13.84
AUDUSD=X    17101      49   22.4   0.94    -2.16  -0.02   -19.76
^GSPC        5003      15   13.3   0.47    -5.89  -0.39    -7.52
^NDX         5003      12   25.0   0.60    -2.70  -0.22    -4.70
^FTSE        6435      15   33.3   4.88   +35.59  +2.19    -3.04
SPY          5002      16   12.5   1.80    +9.55  +0.67    -9.53
GC=F        13539      34   26.5   1.73   +13.87  +0.41    -7.78
SI=F        13536      25   16.0   1.51    +7.26  +0.30    -6.56
CL=F        13318      36   16.7   0.64    -6.72  -0.19    -8.72
NG=F        13294      25   20.0   2.32   +17.14  +0.68    -5.51
AAPL         5003      17    5.9   0.16    -7.35  -0.45    -7.35
MSFT         5003      12   16.7   2.23    +6.46  +0.55    -2.65
NVDA         5003      10   10.0   0.28    -4.57  -0.46    -4.57
TSLA         5003       7   28.6   3.49    +5.57  +0.81    -1.84

AGGREGATE  trades=477  win%=24.1  PF=1.76  avgR=+0.44
```

### Read

- The strategy is **expectancy positive in aggregate** (PF 1.76, avg +0.44R per
  trade across 477 fills) despite a low win rate (24%). That profile is
  intentional for a CHoCH-and-retest model: most setups get clipped, but the
  external-range-liquidity TP delivers large multiples when they hit.
- **Best fits:** crypto (BTC, SOL, ETH) and high-volatility instruments with
  clean impulse/correction structure (FTSE, EURUSD, NG). BTC: +57.5% with PF
  4.68 and only 3.2% max DD.
- **Weakest fits:** US single names (AAPL/NVDA WR <11%) and indices on
  intraday data — they have less obvious sweep liquidity in 1h bars and
  overnight gaps cluster invalid setups. CL=F (oil) suffers the same.
- **Worst drawdown:** AUDUSD at −19.8% from a long losing streak; AvgR of
  +0.44 is the recovery driver.

### Caveats / gotchas

- yfinance hourly data is delayed and has gaps; the 5,003-bar US-equity
  series cover only the last ~2 years of cash sessions, which limits sample
  size for AAPL/MSFT/NVDA/TSLA.
- Same-bar SL+TP touches assume **SL first** (worst case). This biases
  results conservatively.
- TP uses an "older opposite swing" proxy for external range liquidity.
  Replacing this with explicit highest-high/lowest-low over a configurable
  lookback is a one-line edit in `ext_liq_low/high`.
- HTF EMA bias filter is **off** in this run. Enabling it (`use_htf=True`)
  cuts trade count roughly in half on most symbols and tends to lift PF on
  trend-aligned names.
- Default config exactly mirrors the Pine script, so any improvement here
  should be back-applied to `qml_strategy.pine`.

### Next-step ideas

1. Sweep `piv_left/right` ∈ {3, 5, 8} and `fvg_atr_mul` ∈ {0.0, 0.10, 0.25}
   to map the parameter surface per asset class.
2. Add the HTF EMA filter results as a side-by-side column.
3. Per-symbol TF selection (BTC at 1h, FX at 4h, equities at daily).
4. Walk-forward validation with disjoint train/test windows.
