from __future__ import annotations

import pytest

from utrinsight_clean.config import TokenizerConfig
from utrinsight_clean.data import (
    SequenceDataset,
    SequenceExample,
    TokenizedBatch,
    build_collate_fn,
)
from utrinsight_clean.tokenization import Tokenizer


@pytest.fixture
def examples():
    return [
        SequenceExample("s0", "AUGCAUGC" * 4, "AUGCAUGC" * 4, 32),
        SequenceExample("s1", "GGGAAACCC" * 4, "GGGAAACCC" * 4, 36),
        SequenceExample("s2", "AUCGAUCG" * 4, "AUCGAUCG" * 4, 32),
    ]


def test_sequence_example_fields():
    ex = SequenceExample("id0", "ACGT", "ACGU", 4)
    assert ex.sequence_id == "id0"
    assert ex.canonical_sequence == "ACGU"
    assert ex.sequence_length == 4
    assert ex.warning == ""


def test_dataset_len(examples):
    ds = SequenceDataset(examples)
    assert len(ds) == 3


def test_dataset_getitem(examples):
    ds = SequenceDataset(examples, targets=[1.0, 2.0, 3.0])
    item = ds[0]
    assert "target" in item
    assert item["target"] == 1.0


def test_collate_fn_produces_batch(examples):
    tok = Tokenizer(TokenizerConfig())
    collate_fn = build_collate_fn(tok)
    ds = SequenceDataset(examples)
    items = [ds[i] for i in range(len(ds))]
    batch = collate_fn(items)

    assert isinstance(batch, TokenizedBatch)
    assert batch.input_ids.shape[0] == 3
    assert batch.attention_mask.shape == batch.input_ids.shape
    assert len(batch.sequence_ids) == 3


def test_collate_fn_variable_lengths():
    examples = [
        SequenceExample("a", "AUGC" * 7, "AUGC" * 7, 28),
        SequenceExample("b", "AUGCAUGCAUGC" * 4, "AUGCAUGCAUGC" * 4, 48),
    ]
    tok = Tokenizer(TokenizerConfig())
    collate_fn = build_collate_fn(tok)
    ds = SequenceDataset(examples)
    items = [ds[i] for i in range(len(ds))]
    batch = collate_fn(items)

    assert batch.input_ids.shape[1] == batch.lengths.max().item()
    assert not batch.attention_mask[0, -1]


def test_collate_with_targets():
    examples = [
        SequenceExample("a", "AUGC" * 7, "AUGC" * 7, 28),
        SequenceExample("b", "AUGC" * 8, "AUGC" * 8, 32),
    ]
    tok = Tokenizer(TokenizerConfig())
    collate_fn = build_collate_fn(tok)
    ds = SequenceDataset(examples, targets=[1.5, 2.5])
    items = [ds[i] for i in range(len(ds))]
    batch = collate_fn(items)

    assert batch.targets is not None
    assert batch.targets.shape == (2,)
