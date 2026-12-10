from __future__ import annotations

import pytest
import torch

from utrinsight_clean.config import ModelConfig, TokenizerConfig
from utrinsight_clean.model import ModelOutput, UTRInsightModel
from utrinsight_clean.tokenization import Tokenizer


@pytest.fixture
def model():
    cfg = ModelConfig()
    return UTRInsightModel(cfg, pad_id=0)


@pytest.fixture
def tok():
    return Tokenizer(TokenizerConfig())


def _make_batch(tok, sequences):
    input_ids, attention_mask, lengths = tok.batch_encode(sequences)
    seq_lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    return input_ids, attention_mask, seq_lengths


def test_encoder_output_shape(model, tok):
    seqs = ["AUGCAUGC" * 4, "GGGAAACCC" * 4]
    input_ids, mask, seq_lengths = _make_batch(tok, seqs)
    out = model.encoder(input_ids, mask)
    assert out.shape[0] == 2
    assert out.shape[2] == 128


def test_convformer_output_shape(model, tok):
    seqs = ["AUGCAUGC" * 4, "GGGAAACCC" * 4]
    input_ids, mask, seq_lengths = _make_batch(tok, seqs)
    enc_out = model.encoder(input_ids, mask)
    dec_out = model.convformer(enc_out, mask)
    assert dec_out.shape == enc_out.shape


def test_frame_pooling_output_shape(model, tok):
    seqs = ["AUGCAUGC" * 4, "GGGAAACCC" * 4]
    input_ids, mask, seq_lengths = _make_batch(tok, seqs)
    enc_out = model.encoder(input_ids, mask)
    dec_out = model.convformer(enc_out, mask)
    pooled = model.frame_pooling(dec_out, mask, seq_lengths)
    assert pooled.shape == (2, 768)


def test_mlp_output_shape(model, tok):
    seqs = ["AUGCAUGC" * 4, "GGGAAACCC" * 4]
    input_ids, mask, seq_lengths = _make_batch(tok, seqs)
    output = model(input_ids, mask, seq_lengths)
    assert output.prediction.shape == (2, 1)


def test_full_model_output(model, tok):
    seqs = ["AUGCAUGC" * 4, "GGGAAACCC" * 4]
    input_ids, mask, seq_lengths = _make_batch(tok, seqs)
    output = model(input_ids, mask, seq_lengths, return_hidden_states=True, return_embedding=True)
    assert isinstance(output, ModelOutput)
    assert output.encoder_hidden_states is not None
    assert output.decoder_hidden_states is not None
    assert output.pooled_embedding is not None
    assert output.pooled_embedding.shape == (2, 768)


def test_no_nan_with_padding(model, tok):
    seqs = ["AUGC" * 7, "AUGCAUGCAUGCAUGCAUGCAUGCAUGCAUGC"]
    input_ids, mask, seq_lengths = _make_batch(tok, seqs)
    output = model(input_ids, mask, seq_lengths)
    assert not torch.isnan(output.prediction).any()


def test_single_sequence(model, tok):
    seqs = ["AUGCAUGC" * 4]
    input_ids, mask, seq_lengths = _make_batch(tok, seqs)
    output = model(input_ids, mask, seq_lengths)
    assert output.prediction.shape == (1, 1)
