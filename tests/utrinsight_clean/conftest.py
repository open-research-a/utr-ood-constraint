from __future__ import annotations

import pytest
import torch

from utrinsight_clean.config import AppConfig, ModelConfig, PreprocessingConfig, TokenizerConfig
from utrinsight_clean.model import UTRInsightModel
from utrinsight_clean.tokenization import Tokenizer


@pytest.fixture
def default_config():
    return AppConfig()


@pytest.fixture
def preprocessing_config():
    return PreprocessingConfig()


@pytest.fixture
def tokenizer_config():
    return TokenizerConfig()


@pytest.fixture
def tokenizer(tokenizer_config):
    return Tokenizer(tokenizer_config)


@pytest.fixture
def model_config():
    return ModelConfig()


@pytest.fixture
def small_model(model_config, tokenizer):
    return UTRInsightModel(model_config, pad_id=tokenizer.pad_id)


@pytest.fixture
def sample_sequences():
    return [
        "AUGCAUGCAUGCAUGCAUGCAUGCAUGCAUGC",
        "GGGAAACCCUUUGGGAAACCCUUUGGGAAACCC",
        "AUCGAUCGAUCGAUCGAUCGAUCGAUCGAU",
    ]


@pytest.fixture
def tiny_checkpoint(small_model, default_config, tmp_path):
    path = tmp_path / "tiny.pt"
    ckpt = {
        "model_state_dict": small_model.state_dict(),
        "config": default_config.to_dict(),
    }
    torch.save(ckpt, str(path))
    return path
