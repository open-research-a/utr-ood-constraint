from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
from scipy import stats


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        warnings.warn("R2 undefined for constant y_true")
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def compute_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        warnings.warn("Pearson undefined: non-finite values in input")
        return float("nan")
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        warnings.warn("Pearson undefined for constant array")
        return float("nan")
    r, _ = stats.pearsonr(y_true, y_pred)
    return float(r)


def compute_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        warnings.warn("Spearman undefined: non-finite values in input")
        return float("nan")
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        warnings.warn("Spearman undefined for constant array")
        return float("nan")
    rho, _ = stats.spearmanr(y_true, y_pred)
    return float(rho)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_huber_loss(
    y_true: np.ndarray, y_pred: np.ndarray, delta: float = 1.0
) -> float:
    diff = np.abs(y_true - y_pred)
    quadratic = np.minimum(diff, delta)
    linear = diff - quadratic
    return float(np.mean(0.5 * quadratic**2 + delta * linear))


def compute_all_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, huber_delta: float = 1.0
) -> Dict[str, float]:
    return {
        "r2": compute_r2(y_true, y_pred),
        "pearson": compute_pearson(y_true, y_pred),
        "spearman": compute_spearman(y_true, y_pred),
        "rmse": compute_rmse(y_true, y_pred),
        "mae": compute_mae(y_true, y_pred),
        "huber_loss": compute_huber_loss(y_true, y_pred, huber_delta),
    }
