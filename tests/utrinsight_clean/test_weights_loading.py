from __future__ import annotations

import pytest
import torch

from utrinsight_clean.config import ModelConfig
from utrinsight_clean.model import UTRInsightModel
from utrinsight_clean.weights import (
    _extract_state_dict,
    inspect_checkpoint,
    load_weights,
)


@pytest.fixture
def model():
    return UTRInsightModel(ModelConfig(), pad_id=0)


@pytest.fixture
def ckpt_path(model, tmp_path):
    path = tmp_path / "test.pt"
    torch.save({"model_state_dict": model.state_dict()}, str(path))
    return path


def test_inspect_returns_dataframe(ckpt_path):
    df = inspect_checkpoint(ckpt_path)
    assert "key" in df.columns
    assert "shape" in df.columns
    assert len(df) > 0


def test_extract_model_state_dict():
    sd = {"layer.weight": torch.randn(3, 3)}
    result = _extract_state_dict({"model_state_dict": sd})
    assert "layer.weight" in result


def test_extract_state_dict_key():
    sd = {"layer.weight": torch.randn(3, 3)}
    result = _extract_state_dict({"state_dict": sd})
    assert "layer.weight" in result


def test_extract_raw_state_dict():
    sd = {"layer.weight": torch.randn(3, 3)}
    result = _extract_state_dict(sd)
    assert "layer.weight" in result


def test_strip_module_prefix():
    sd = {"module.layer.weight": torch.randn(3, 3)}
    ckpt_path = "/tmp/_test_strip_module.pt"
    torch.save({"model_state_dict": sd}, ckpt_path)
    model = torch.nn.Linear(3, 3)
    load_weights(model, ckpt_path, strict=False)


def test_load_weights_cpu(model, ckpt_path):
    load_weights(model, ckpt_path, strict=False, map_location="cpu")


def test_lm_head_weight_is_tied_to_token_embedding():
    """ESM-2 reuses the token embedding as the output projection.

    The published UTR-Insight checkpoint stores the two under separate names
    with identical values; an untied copy here would drift apart as soon as the
    embedding is trained, which would make pseudo-perplexity computed on our
    own checkpoint incomparable with the published one.
    """
    from utrinsight_clean.encoder import EncoderConfig, EncoderStack

    cfg = EncoderConfig(hidden_size=32, num_layers=1, num_attention_heads=2,
                        intermediate_size=64, use_rotary=True)
    enc = EncoderStack(cfg)
    assert enc.lm_head.weight is enc.embed_tokens.embedding.weight

    enc.reinit_embed_tokens(vocab_size=10)
    assert enc.lm_head.weight is enc.embed_tokens.embedding.weight
    assert enc.lm_head.weight.shape == (10, cfg.hidden_size)


def test_stale_lm_head_entry_is_dropped_not_applied(caplog):
    """A checkpoint from an untied build must not overwrite the embedding.

    ``load_state_dict`` writes tied names in order, so without intervention the
    stale ``lm_head.weight`` would land in the embedding and silently change
    every prediction.
    """
    import logging

    import torch

    from utrinsight_clean.encoder import EncoderConfig, EncoderStack
    from utrinsight_clean.weights import _resolve_tied_parameters

    cfg = EncoderConfig(hidden_size=32, num_layers=1, num_attention_heads=2,
                        intermediate_size=64, use_rotary=True)
    enc = EncoderStack(cfg)
    enc.reinit_embed_tokens(vocab_size=10)

    trained = torch.randn(10, cfg.hidden_size)
    sd = {
        "embed_tokens.embedding.weight": trained,
        "lm_head.weight": torch.randn(10, cfg.hidden_size),
    }
    with caplog.at_level(logging.WARNING, logger="utrinsight_clean"):
        resolved = _resolve_tied_parameters(enc, sd)

    assert "lm_head.weight" not in resolved
    assert torch.equal(resolved["embed_tokens.embedding.weight"], trained)
    assert "Dropping lm_head.weight" in caplog.text


def test_tied_disagreement_outside_lm_head_is_an_error():
    import pytest
    import torch

    from utrinsight_clean.weights import _resolve_tied_parameters

    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(3, 3, bias=False)
            self.b = torch.nn.Linear(3, 3, bias=False)
            self.b.weight = self.a.weight

    sd = {"a.weight": torch.zeros(3, 3), "b.weight": torch.ones(3, 3)}
    with pytest.raises(ValueError, match="tied parameters"):
        _resolve_tied_parameters(Tied(), sd)
