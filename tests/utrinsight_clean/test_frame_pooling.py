from __future__ import annotations

import pytest
import torch

from utrinsight_clean.frame_pooling import FramePooling


@pytest.fixture
def fp():
    return FramePooling(hidden_size=128, reverse=True, pooling_modes=["max", "mean"])


def test_output_shape(fp):
    hidden = torch.randn(2, 12, 128)
    mask = torch.ones(2, 12, dtype=torch.bool)
    seq_lengths = torch.tensor([10, 10])
    out = fp(hidden, mask, seq_lengths)
    assert out.shape == (2, 768)


def test_output_dim_attribute(fp):
    assert fp.output_dim == 768


def test_no_nan_output(fp):
    hidden = torch.randn(2, 12, 128)
    mask = torch.ones(2, 12, dtype=torch.bool)
    seq_lengths = torch.tensor([10, 10])
    out = fp(hidden, mask, seq_lengths)
    assert not torch.isnan(out).any()


def test_empty_frame_no_nan():
    fp = FramePooling(hidden_size=128, reverse=True, pooling_modes=["max", "mean"])
    hidden = torch.randn(1, 4, 128)
    mask = torch.ones(1, 4, dtype=torch.bool)
    seq_lengths = torch.tensor([2])
    out = fp(hidden, mask, seq_lengths)
    assert not torch.isnan(out).any()
    assert out.shape == (1, 768)


def test_single_token():
    fp = FramePooling(hidden_size=128, reverse=True, pooling_modes=["max", "mean"])
    hidden = torch.randn(1, 3, 128)
    mask = torch.ones(1, 3, dtype=torch.bool)
    seq_lengths = torch.tensor([1])
    out = fp(hidden, mask, seq_lengths)
    assert not torch.isnan(out).any()
    assert out.shape == (1, 768)


def test_variable_lengths():
    fp = FramePooling(hidden_size=128, reverse=True, pooling_modes=["max", "mean"])
    hidden = torch.randn(2, 15, 128)
    mask = torch.ones(2, 15, dtype=torch.bool)
    mask[0, 10:] = False
    seq_lengths = torch.tensor([8, 13])
    out = fp(hidden, mask, seq_lengths)
    assert out.shape == (2, 768)
    assert not torch.isnan(out).any()
