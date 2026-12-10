from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from utrinsight_clean.weights import inspect_checkpoint

logger = logging.getLogger("utrinsight_clean")


def run_checkpoint_inspection(
    checkpoint_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    df = inspect_checkpoint(checkpoint_path)

    logger.info("Checkpoint: %s", checkpoint_path)
    logger.info("Total parameters: %d", len(df))
    logger.info("Total elements: %d", df["numel"].sum())

    if output_path is not None:
        df.to_csv(str(output_path), sep="\t", index=False)
        logger.info("Saved inspection to %s", output_path)

    return df
