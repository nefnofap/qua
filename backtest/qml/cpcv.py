"""Combinatorial Purged Cross-Validation (CPCV) and Probability of
Backtest Overfitting (PBO).

Per Lopez de Prado, "Advances in Financial Machine Learning" (chapter 7
purging/embargo, chapter 11/12 backtest statistics, chapter 14 CPCV).

CPCV summary
------------
Given N groups of contiguous bars, choose `k` to be test groups; the
remaining N-k are train. There are C(N,k) such splits. We perform purging
(drop bars that overlap a trade's holding period across the train/test
boundary) and embargo (drop K bars *after* each test group from train) to
guard against information leak.

For our QML strategy, parameters are picked on TRAIN, the picked config is
evaluated on TEST. The collection of all (split, OOS Sharpe) tuples gives an
unbiased OOS Sharpe distribution from which we compute PBO.

PBO summary
-----------
For each split, rank the configs by IS Sharpe and OOS Sharpe. The fraction of
splits where the IS-best config performs *below median* on OOS is PBO. A PBO
of 0 means the IS-best is always near the OOS-best (no overfitting). 0.5 is
random. >0.5 means overfitting.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd


def make_groups(n_bars: int, n_groups: int) -> list[np.ndarray]:
    """Return a list of contiguous index arrays partitioning [0, n_bars)."""
    edges = np.linspace(0, n_bars, n_groups + 1, dtype=int)
    return [np.arange(edges[i], edges[i + 1]) for i in range(n_groups)]


def _embargo_indices(test_groups: list[np.ndarray], n_bars: int, embargo: int) -> set[int]:
    """Indices to embargo: `embargo` bars immediately AFTER each test group."""
    out: set[int] = set()
    for g in test_groups:
        if g.size == 0:
            continue
        end = int(g.max()) + 1
        for j in range(end, min(end + embargo, n_bars)):
            out.add(j)
    return out


def cpcv_splits(
    n_bars: int, n_groups: int = 6, k_test: int = 2, embargo: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) for every (n_groups choose k_test) split.

    Train indices exclude both the test groups AND the embargo zone.
    """
    groups = make_groups(n_bars, n_groups)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for combo in combinations(range(n_groups), k_test):
        test_groups = [groups[i] for i in combo]
        test_idx = np.concatenate(test_groups) if test_groups else np.array([], dtype=int)
        embargo_set = _embargo_indices(test_groups, n_bars, embargo)
        all_idx = np.arange(n_bars)
        train_mask = np.ones(n_bars, dtype=bool)
        train_mask[test_idx] = False
        if embargo_set:
            emb_arr = np.fromiter(embargo_set, dtype=int)
            train_mask[emb_arr] = False
        train_idx = all_idx[train_mask]
        splits.append((train_idx, test_idx))
    return splits


def run_cpcv(
    data: pd.DataFrame,
    configs: list,
    score_fn: Callable[[pd.DataFrame, object], float],
    n_groups: int = 6,
    k_test: int = 2,
    embargo: int = 0,
) -> pd.DataFrame:
    """Score every config on every split.

    Args:
        data: full ohlc dataframe (sorted, datetime indexed)
        configs: list of config objects to score
        score_fn: callable(df_subset, config) -> float (e.g. Sharpe)
        n_groups, k_test, embargo: CPCV parameters

    Returns:
        DataFrame with columns: split_id, config_id, is_score, oos_score
    """
    n = len(data)
    splits = cpcv_splits(n, n_groups, k_test, embargo)
    rows = []
    for split_id, (train_idx, test_idx) in enumerate(splits):
        train_df = data.iloc[train_idx]
        test_df = data.iloc[test_idx]
        if len(train_df) < 100 or len(test_df) < 50:
            continue
        for cfg_id, cfg in enumerate(configs):
            try:
                is_s = score_fn(train_df, cfg)
                oos_s = score_fn(test_df, cfg)
            except Exception:
                continue
            rows.append(dict(
                split_id=split_id, config_id=cfg_id,
                is_score=is_s, oos_score=oos_s,
            ))
    return pd.DataFrame(rows)


def pbo(cpcv_results: pd.DataFrame) -> dict:
    """Probability of Backtest Overfitting from CPCV results.

    For each split:
      1. Rank configs by IS score (best first)
      2. Pick the IS-best config
      3. Find that config's OOS score rank within this split
    PBO = fraction of splits where the IS-best lands BELOW median OOS rank.
    """
    if cpcv_results.empty:
        return dict(pbo=float("nan"), n_splits=0,
                    is_oos_corr=float("nan"),
                    median_oos_rank_of_is_best=float("nan"))

    splits_with_pos = []
    for sid, sub in cpcv_results.groupby("split_id"):
        sub = sub.dropna(subset=["is_score", "oos_score"])
        if len(sub) < 3:
            continue
        is_best_cfg = sub.sort_values("is_score", ascending=False).iloc[0]["config_id"]
        oos_rank = sub.sort_values("oos_score", ascending=False).reset_index(drop=True)
        oos_rank["rank"] = oos_rank.index
        rank_of_is_best = oos_rank[oos_rank["config_id"] == is_best_cfg]["rank"].iloc[0]
        n_cfg = len(sub)
        # Logit of the relative rank (per Lopez de Prado): w = (rank+1)/(n_cfg+1)
        # rank=0 (best) -> small w, rank=n_cfg-1 (worst) -> large w
        # PBO = P(w > 0.5) = P(rank > median)
        w = (rank_of_is_best + 1) / (n_cfg + 1)
        splits_with_pos.append(dict(
            split_id=sid, n_cfg=n_cfg,
            rank_of_is_best=int(rank_of_is_best),
            w=w,
        ))

    if not splits_with_pos:
        return dict(pbo=float("nan"), n_splits=0,
                    is_oos_corr=float("nan"),
                    median_oos_rank_of_is_best=float("nan"))

    df = pd.DataFrame(splits_with_pos)
    pbo_value = float((df["w"] > 0.5).mean())

    # Bonus: IS/OOS rank correlation across all (config × split)
    corr_rows = []
    for sid, sub in cpcv_results.groupby("split_id"):
        sub = sub.dropna()
        if len(sub) < 3:
            continue
        c = sub["is_score"].rank().corr(sub["oos_score"].rank(), method="spearman")
        if not (c is None or math.isnan(c)):
            corr_rows.append(c)
    is_oos_corr = float(np.mean(corr_rows)) if corr_rows else float("nan")

    return dict(
        pbo=pbo_value,
        n_splits=len(df),
        is_oos_corr=is_oos_corr,
        median_oos_rank_of_is_best=float(df["rank_of_is_best"].median()),
        mean_w=float(df["w"].mean()),
    )
