from __future__ import annotations

import random

from utrinsight_clean.predict import Predictor, SequenceEmbedderProtocol, SequenceScorerProtocol


def test_predictor_satisfies_scorer(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    assert isinstance(predictor, SequenceScorerProtocol)


def test_predictor_satisfies_embedder(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    assert isinstance(predictor, SequenceEmbedderProtocol)


def test_predict_sequences_schema(tiny_checkpoint, sample_sequences):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    df = predictor.predict_sequences(sample_sequences)
    required = {
        "sequence_id", "original_sequence", "canonical_sequence",
        "sequence_length", "predicted_mrl", "status", "warning",
    }
    assert required.issubset(set(df.columns))


def test_toy_ga_loop(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    rng = random.Random(42)
    alphabet = "ACGU"

    population = [
        "".join(rng.choices(alphabet, k=50)) for _ in range(20)
    ]

    results = predictor.predict_sequences(population)
    valid = results[results["status"] == "ok"]
    top_k = valid.nlargest(5, "predicted_mrl")

    assert len(top_k) <= 5
    assert "predicted_mrl" in top_k.columns


def test_invalid_sequence_handled(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    seqs = [
        "AUGCAUGCAUGCAUGCAUGCAUGCAUGCAUGC",
        "XXXINVALID" * 4,
        "GGGAAACCCUUUGGGAAACCCUUUGGGAAACCC",
    ]
    df = predictor.predict_sequences(seqs)
    assert len(df) == 3
    statuses = df["status"].tolist()
    assert "invalid_sequence" in statuses
    assert "ok" in statuses
