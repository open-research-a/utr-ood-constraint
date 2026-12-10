"""UTR-Insight Clean: independent implementation for 5' UTR MRL prediction."""

from __future__ import annotations


class UTRInsightError(Exception):
    pass


class InvalidSequenceError(UTRInsightError):
    pass


class CheckpointError(UTRInsightError):
    pass


class ConfigError(UTRInsightError):
    pass


class UnresolvedConfigError(ConfigError):
    pass


def __getattr__(name: str):
    if name == "Predictor":
        from utrinsight_clean.predict import Predictor
        return Predictor
    if name == "Trainer":
        from utrinsight_clean.train import Trainer
        return Trainer
    if name == "AppConfig":
        from utrinsight_clean.config import AppConfig
        return AppConfig
    if name == "UTRInsightModel":
        from utrinsight_clean.model import UTRInsightModel
        return UTRInsightModel
    if name == "ModelOutput":
        from utrinsight_clean.model import ModelOutput
        return ModelOutput
    if name == "load_pretrained":
        from utrinsight_clean.api import load_pretrained
        return load_pretrained
    if name == "predict_sequences":
        from utrinsight_clean.api import predict_sequences
        return predict_sequences
    raise AttributeError(f"module 'utrinsight_clean' has no attribute {name!r}")
