from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from utrinsight_clean.metrics import (
    compute_all_metrics,
    compute_huber_loss,
    compute_mae,
    compute_pearson,
    compute_r2,
    compute_rmse,
    compute_spearman,
)


def test_r2_perfect():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert compute_r2(y, y) == pytest.approx(1.0)


def test_r2_mean_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pred = np.full_like(y, y.mean())
    assert compute_r2(y, pred) == pytest.approx(0.0)


def test_r2_constant_true():
    y = np.array([3.0, 3.0, 3.0])
    pred = np.array([1.0, 2.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compute_r2(y, pred)
    assert math.isnan(result)


def test_pearson_perfect():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert compute_pearson(y, y) == pytest.approx(1.0)


def test_pearson_constant():
    y = np.array([3.0, 3.0, 3.0])
    pred = np.array([1.0, 2.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compute_pearson(y, pred)
    assert math.isnan(result)


def test_spearman_monotonic():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert compute_spearman(y, y) == pytest.approx(1.0)


def test_spearman_constant():
    y = np.array([3.0, 3.0, 3.0])
    pred = np.array([1.0, 2.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compute_spearman(y, pred)
    assert math.isnan(result)


def test_rmse_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert compute_rmse(y, y) == pytest.approx(0.0)


def test_rmse_known():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([2.0, 3.0, 4.0])
    assert compute_rmse(y, pred) == pytest.approx(1.0)


def test_mae_known():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([2.0, 3.0, 4.0])
    assert compute_mae(y, pred) == pytest.approx(1.0)


def test_huber_loss_small_error():
    y = np.array([1.0, 2.0, 3.0])
    pred = np.array([1.1, 2.1, 3.1])
    result = compute_huber_loss(y, pred, delta=1.0)
    assert result > 0
    assert result < 0.1


def test_compute_all_metrics_keys():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pred = np.array([1.1, 2.2, 2.9, 4.1, 4.8])
    m = compute_all_metrics(y, pred)
    expected_keys = {"r2", "pearson", "spearman", "rmse", "mae", "huber_loss"}
    assert set(m.keys()) == expected_keys
