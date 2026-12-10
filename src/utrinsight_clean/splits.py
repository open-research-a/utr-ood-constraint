from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger("utrinsight_clean")


def paper_mrl_split(
    df: pd.DataFrame,
    dataset_column: str = "dataset_name",
    total_reads_column: str = "total_reads",
    random50_name: str = "Random_50",
    random_vary_name: str = "Random_vary",
    human_vary_name: str = "Human_vary",
    random50_valid_n: int = 20000,
    vary_valid_n: int = 7600,
    human_vary_n: int = 7600,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    train_parts = []
    valid_parts = []
    test_parts = []

    for name, top_n, is_test in [
        (random50_name, random50_valid_n, False),
        (random_vary_name, vary_valid_n, False),
        (human_vary_name, human_vary_n, True),
    ]:
        subset = df[df[dataset_column] == name].copy()
        if subset.empty:
            logger.warning("No rows found for dataset '%s'", name)
            continue

        subset = subset.sort_values(total_reads_column, ascending=False, kind="mergesort")
        n_ties = 0
        if len(subset) >= top_n:
            boundary_val = subset[total_reads_column].iloc[top_n - 1]
            n_ties = (subset[total_reads_column] == boundary_val).sum()
        if n_ties > 1:
            logger.info("Dataset '%s': %d ties at rank %d boundary", name, n_ties, top_n)

        top = subset.head(top_n)
        rest = subset.iloc[top_n:]

        if is_test:
            test_parts.append(top)
        else:
            valid_parts.append(top)
            train_parts.append(rest)

    result: Dict[str, pd.DataFrame] = {}
    if train_parts:
        result["train"] = pd.concat(train_parts, ignore_index=True)
    else:
        result["train"] = pd.DataFrame()
    if valid_parts:
        result["valid"] = pd.concat(valid_parts, ignore_index=True)
    else:
        result["valid"] = pd.DataFrame()
    if test_parts:
        result["test"] = pd.concat(test_parts, ignore_index=True)
    else:
        result["test"] = pd.DataFrame()

    for key, part in result.items():
        logger.info("Split '%s': %d rows", key, len(part))

    return result


def random_split(
    df: pd.DataFrame,
    train_frac: float = 0.8,
    valid_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    rng = np.random.RandomState(seed)
    n = len(df)
    indices = rng.permutation(n)

    n_train = int(n * train_frac)
    n_valid = int(n * valid_frac)

    train_idx = indices[:n_train]
    valid_idx = indices[n_train: n_train + n_valid]
    test_idx = indices[n_train + n_valid:]

    return {
        "train": df.iloc[train_idx].reset_index(drop=True),
        "valid": df.iloc[valid_idx].reset_index(drop=True),
        "test": df.iloc[test_idx].reset_index(drop=True),
    }


def assign_split_column(
    df: pd.DataFrame,
    strategy: str = "random",
    **kwargs,
) -> pd.DataFrame:
    if strategy == "paper_mrl":
        splits = paper_mrl_split(df, **kwargs)
    elif strategy == "random":
        splits = random_split(df, **kwargs)
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

    result = df.copy()
    result["split"] = ""
    for split_name, split_df in splits.items():
        if not split_df.empty:
            result.loc[split_df.index, "split"] = split_name
    return result
