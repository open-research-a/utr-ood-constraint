from __future__ import annotations

import pytest
import torch

from utrinsight_clean import InvalidSequenceError
from utrinsight_clean.config import TokenizerConfig
from utrinsight_clean.tokenization import Tokenizer


@pytest.fixture
def tok():
    return Tokenizer(TokenizerConfig())


def test_token_ids_with_bos_eos(tok):
    ids = tok.encode("ACGU")
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert len(ids) == 6


def test_no_bos_eos():
    cfg = TokenizerConfig(add_bos=False, add_eos=False)
    tok = Tokenizer(cfg)
    ids = tok.encode("ACGU")
    assert len(ids) == 4
    assert ids[0] != tok.bos_id


def test_padding(tok):
    input_ids, mask, lengths = tok.batch_encode(["AC", "ACGU"])
    assert input_ids.shape[0] == 2
    assert input_ids.shape[1] == lengths.max().item()
    assert not mask[0, -1]
    assert mask[1, -1]


def test_attention_mask(tok):
    _, mask, _ = tok.batch_encode(["AC", "ACGU"])
    assert mask.dtype == torch.bool
    assert mask[0].sum() == 4
    assert mask[1].sum() == 6


def test_unknown_token_error(tok):
    with pytest.raises(InvalidSequenceError, match="Unknown token"):
        tok.encode("ACGX")


def test_unknown_token_unk():
    cfg = TokenizerConfig(unknown_token_policy="unk")
    tok = Tokenizer(cfg)
    ids = tok.encode("ACGX")
    assert tok.unk_id in ids


def test_vocab_size(tok):
    assert tok.vocab_size == 9


def test_roundtrip(tok):
    original = "ACGU"
    ids = tok.encode(original)
    decoded = tok.decode(ids)
    assert decoded == original


def test_batch_encode_shapes(tok):
    seqs = ["ACGU", "AC", "ACGUACGU"]
    input_ids, mask, lengths = tok.batch_encode(seqs)
    assert input_ids.shape[0] == 3
    assert mask.shape == input_ids.shape
    assert lengths.shape == (3,)
