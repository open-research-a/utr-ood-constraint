"""High-level API for loading and running the UTR-Insight paper model.

Usage::

    from utrinsight_clean.api import load_pretrained, predict_sequences

    predictor = load_pretrained("/path/to/model_paper.pkl")
    scores = predict_sequences(predictor, ["ATGCATGC", "GGGAAACCC"])
"""

from __future__ import annotations

import importlib.resources
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import yaml

from utrinsight_clean.config import AppConfig
from utrinsight_clean.predict import Predictor


def _bundled_config_dir() -> Path:
    ref = importlib.resources.files("utrinsight_clean.configs")
    return Path(str(ref))


def load_pretrained(
    checkpoint_path: Union[str, Path],
    weight_mapping_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
) -> Predictor:
    """Load the paper model from a checkpoint file.

    Parameters
    ----------
    checkpoint_path
        Path to the checkpoint file (e.g. ``model_paper.pkl``).
    weight_mapping_path
        Path to the weight-mapping YAML. When *None*, the bundled
        ``paper_weight_mapping.yaml`` is used.
    device
        ``"cpu"`` or ``"cuda"``.

    Returns
    -------
    Predictor
        Ready-to-use predictor with the paper model configuration.
    """
    cfg_dir = _bundled_config_dir()
    app_config = AppConfig.from_toml(cfg_dir / "paper_model.toml")

    if weight_mapping_path is None:
        weight_mapping_path = cfg_dir / "paper_weight_mapping.yaml"

    with open(weight_mapping_path) as f:
        wm = yaml.safe_load(f)

    return Predictor.from_checkpoint(
        checkpoint_path,
        device=device,
        strict=False,
        config=app_config,
        weight_mapping=wm,
        experiment_indicator=[1.0, 0.0],
    )


def predict_sequences(
    predictor: Predictor,
    sequences: List[str],
    experiment_indicator: Optional[List[float]] = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Predict MRL scores for a list of DNA sequences.

    Parameters
    ----------
    predictor
        A :class:`Predictor` returned by :func:`load_pretrained`.
    sequences
        DNA sequences (characters A, C, G, T).
    experiment_indicator
        Override the default experiment indicator (e.g. ``[1.0, 0.0]``).
    batch_size
        Inference batch size.

    Returns
    -------
    np.ndarray
        Predicted MRL values, shape ``(len(sequences),)``.
    """
    return predictor.predict_scores(
        sequences,
        batch_size=batch_size,
        experiment_indicator=experiment_indicator,
    )
