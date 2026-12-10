from __future__ import annotations

from utrinsight_clean.predict import Predictor, SequenceEmbedderProtocol, SequenceScorerProtocol


def test_predictor_from_checkpoint(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    assert predictor is not None


def test_predict_sequences_returns_dataframe(tiny_checkpoint, sample_sequences):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    df = predictor.predict_sequences(sample_sequences)
    assert len(df) == len(sample_sequences)


def test_predict_schema(tiny_checkpoint, sample_sequences):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    df = predictor.predict_sequences(sample_sequences)
    required = {
        "sequence_id", "original_sequence", "canonical_sequence",
        "sequence_length", "predicted_mrl", "status", "warning",
    }
    assert required.issubset(set(df.columns))


def test_predict_cpu(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    df = predictor.predict_sequences(["AUGCAUGC" * 5])
    assert len(df) == 1
    assert df.iloc[0]["status"] == "ok"


def test_invalid_sequence_status(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    df = predictor.predict_sequences(["XXXYYY" * 5])
    assert len(df) == 1
    assert df.iloc[0]["status"] == "invalid_sequence"


def test_embed_sequences_returns_dataframe(tiny_checkpoint, sample_sequences):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    df = predictor.embed_sequences(sample_sequences, layer="pooled")
    assert "embedding" in df.columns
    assert len(df) == len(sample_sequences)


def test_scorer_protocol(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    assert isinstance(predictor, SequenceScorerProtocol)


def test_embedder_protocol(tiny_checkpoint):
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    assert isinstance(predictor, SequenceEmbedderProtocol)


def test_predict_scores(tiny_checkpoint, sample_sequences):
    import numpy as np
    predictor = Predictor.from_checkpoint(tiny_checkpoint, device="cpu")
    scores = predictor.predict_scores(sample_sequences)
    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(sample_sequences)
