"""Strategy configuration."""
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ---- structure ----
    piv_left: int = 5
    piv_right: int = 5

    # ---- sign of weakness ----
    use_sow: bool = True
    sow_bars: int = 5
    sow_wick: float = 0.55

    # ---- FVG ----
    use_fvg: bool = True
    fvg_atr_mul: float = 0.10

    # ---- order block ----
    ob_lookback: int = 30

    # ---- HTF EMA bias ----
    use_htf: bool = False
    htf_resample: str = "1D"
    htf_ema_len: int = 50

    # ---- v3: MTF stacked confluence (HTF QML state) ----
    use_mtf_qml: bool = False        # require HTF QML bias to agree with LTF
    mtf_resample: str = "4h"
    mtf_piv_left: int = 5
    mtf_piv_right: int = 5

    # ---- v3: volatility regime gate ----
    use_regime: bool = False
    regime_window: int = 20          # bars in realised-vol window
    regime_pct_lookback: int = 500   # bars to compute percentile rank
    regime_lo: float = 0.20          # accept setups in [lo, hi] band
    regime_hi: float = 0.85
    regime_proxy_symbol: str = ""    # optional ticker (e.g. "^VIX")

    # ---- v3: external range liquidity (swing-of-swings) ----
    use_major_swings_for_tp: bool = False  # if true, ext_liq uses confirmed pivots

    # ---- entry ----
    entry_mode: str = "QML"          # "QML" | "EQ"

    # ---- stops / targets ----
    sl_atr_mul: float = 0.25
    tp_mode: str = "ext_liq"         # "ext_liq" | "rr"
    tp_rr: float = 3.0               # used when tp_mode == "rr"
    ext_liq_lookback: int = 50       # bars to scan for external range liquidity
    min_rr: float = 1.5              # reject setups below this planned RR

    # ---- management ----
    use_partial: bool = True
    partial_at_rr: float = 1.0       # take half off at this RR
    partial_frac: float = 0.5        # fraction closed
    move_be_at_partial: bool = True  # raise stop to breakeven on partial
    use_trail: bool = True
    trail_atr_mul: float = 2.0       # ATR-distance trailing stop after partial

    # ---- expiry ----
    zone_ttl: int = 80

    # ---- sizing / costs ----
    initial_equity: float = 10_000.0
    risk_per_trade: float = 0.01
    fee_bps: float = 2.0             # per side, in basis points

    def as_dict(self) -> dict:
        return asdict(self)
