from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utrinsight_clean.config import AppConfig
from utrinsight_clean.predict import Predictor
from utrinsight_clean.train import Trainer


def _make_toy_csv(path: Path, n: int = 50, seed: int = 42) -> None:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        length = rng.randint(25, 60)
        seq = "".join(rng.choices("ACGU", k=length))
        mrl = rng.gauss(2.0, 0.5)
        rows.append({"sequence_id": f"seq_{i}", "sequence": seq, "mrl": mrl})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def toy_config(tmp_path):
    train_csv = tmp_path / "train.csv"
    valid_csv = tmp_path / "valid.csv"
    _make_toy_csv(train_csv, n=50, seed=42)
    _make_toy_csv(valid_csv, n=10, seed=99)

    config = AppConfig()
    config.project.output_dir = str(tmp_path / "run")
    config.project.seed = 42
    config.data.train_csv = str(train_csv)
    config.data.valid_csv = str(valid_csv)
    config.data.sequence_column = "sequence"
    config.data.target_column = "mrl"
    config.data.id_column = "sequence_id"
    config.training.epochs = 2
    config.training.batch_size = 16
    config.preprocessing.length_out_of_domain_action = "ignore"
    return config


def test_training_completes(toy_config):
    trainer = Trainer(toy_config)
    output_dir = trainer.fit()
    assert Path(output_dir).exists()


def test_metrics_csv_created(toy_config):
    trainer = Trainer(toy_config)
    output_dir = trainer.fit()
    metrics_path = Path(output_dir) / "metrics.csv"
    assert metrics_path.exists()
    df = pd.read_csv(metrics_path)
    assert len(df) == 2
    assert "epoch" in df.columns
    assert "valid_r2" in df.columns


def test_checkpoint_saved(toy_config):
    trainer = Trainer(toy_config)
    output_dir = trainer.fit()
    best_path = Path(output_dir) / "checkpoints" / "best.pt"
    last_path = Path(output_dir) / "checkpoints" / "last.pt"
    assert best_path.exists()
    assert last_path.exists()


def test_reinference_from_checkpoint(toy_config):
    trainer = Trainer(toy_config)
    output_dir = trainer.fit()
    ckpt_path = Path(output_dir) / "checkpoints" / "best.pt"

    predictor = Predictor.from_checkpoint(ckpt_path, device="cpu")
    results = predictor.predict_sequences(["AUGCAUGCAUGCAUGCAUGCAUGCAUGCAUGC"])
    assert len(results) == 1
    assert "predicted_mrl" in results.columns


def test_seed_reproducibility(toy_config):
    toy_config.project.output_dir = str(Path(toy_config.project.output_dir).parent / "run1")
    trainer1 = Trainer(toy_config)
    out1 = trainer1.fit()
    m1 = pd.read_csv(Path(out1) / "metrics.csv")

    toy_config.project.output_dir = str(Path(toy_config.project.output_dir).parent / "run2")
    trainer2 = Trainer(toy_config)
    out2 = trainer2.fit()
    m2 = pd.read_csv(Path(out2) / "metrics.csv")

    np.testing.assert_allclose(
        m1["train_loss"].astype(float).values,
        m2["train_loss"].astype(float).values,
        rtol=1e-4,
    )
