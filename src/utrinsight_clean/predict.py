from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Union, runtime_checkable

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from utrinsight_clean.config import AppConfig, PreprocessingConfig
from utrinsight_clean.data import (
    SequenceDataset,
    build_collate_fn,
    prepare_examples,
)
from utrinsight_clean.embeddings import extract_embeddings
from utrinsight_clean.model import UTRInsightModel
from utrinsight_clean.tokenization import Tokenizer
from utrinsight_clean.weights import load_weights

logger = logging.getLogger("utrinsight_clean")


@runtime_checkable
class SequenceScorerProtocol(Protocol):
    def predict_sequences(
        self, sequences: List[str], batch_size: int = 32
    ) -> pd.DataFrame:
        ...


@runtime_checkable
class SequenceEmbedderProtocol(Protocol):
    def embed_sequences(
        self, sequences: List[str], batch_size: int = 32, layer: str = "pooled"
    ) -> pd.DataFrame:
        ...


class Predictor:
    def __init__(
        self,
        model: UTRInsightModel,
        tokenizer: Tokenizer,
        preprocessing_config: PreprocessingConfig,
        device: str = "cpu",
        checkpoint_path: str = "",
        model_name: str = "utrinsight-clean",
        experiment_indicator: Optional[List[float]] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.preprocessing_config = preprocessing_config
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.model_name = model_name
        self.experiment_indicator = experiment_indicator
        self.model.to(device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: str = "cpu",
        strict: bool = False,
        config_overrides: Optional[Dict] = None,
        weight_mapping: Optional[Union[Dict[str, str], str, Path]] = None,
        experiment_indicator: Optional[List[float]] = None,
        config: Optional[AppConfig] = None,
    ) -> Predictor:
        if config is not None:
            app_config = config
        else:
            ckpt = torch.load(str(checkpoint_path), map_location="cpu")

            if isinstance(ckpt, dict) and "config" in ckpt:
                raw_config = ckpt["config"]
                if isinstance(raw_config, dict):
                    app_config = AppConfig(**raw_config)
                else:
                    app_config = AppConfig()
            else:
                app_config = AppConfig()

        if config_overrides:
            for key, val in config_overrides.items():
                parts = key.split(".")
                obj = app_config
                for p in parts[:-1]:
                    obj = getattr(obj, p)
                setattr(obj, parts[-1], val)

        wm: Optional[Dict[str, str]] = None
        if isinstance(weight_mapping, (str, Path)):
            with open(weight_mapping) as f:
                wm = yaml.safe_load(f)
        elif isinstance(weight_mapping, dict):
            wm = weight_mapping

        tok_config = app_config.tokenizer
        tokenizer = Tokenizer(tok_config)

        model = UTRInsightModel(
            app_config.model,
            pad_id=tokenizer.pad_id,
            mask_idx=tokenizer.mask_id,
        )
        load_weights(
            model, checkpoint_path, weight_mapping=wm,
            strict=strict, map_location="cpu",
        )
        model.to(device)

        return cls(
            model=model,
            tokenizer=tokenizer,
            preprocessing_config=app_config.preprocessing,
            device=device,
            checkpoint_path=str(checkpoint_path),
            model_name=app_config.project.name,
            experiment_indicator=experiment_indicator,
        )

    def _resolve_experiment_indicator(
        self,
        experiment_indicator: Optional[List[float]],
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        ei = experiment_indicator if experiment_indicator is not None else self.experiment_indicator
        if ei is None:
            return None
        t = torch.tensor([ei], device=self.device).expand(batch_size, -1)
        return t

    @torch.inference_mode()
    def predict_sequences(
        self,
        sequences: List[str],
        batch_size: int = 32,
        experiment_indicator: Optional[List[float]] = None,
    ) -> pd.DataFrame:
        examples, failed = prepare_examples(sequences, self.preprocessing_config)

        rows: List[Dict] = []
        for f in failed:
            rows.append({
                "sequence_id": f["sequence_id"],
                "original_sequence": f["original_sequence"],
                "canonical_sequence": "",
                "sequence_length": 0,
                "predicted_mrl": float("nan"),
                "status": "invalid_sequence",
                "warning": f["reason"],
                "checkpoint_path": self.checkpoint_path,
                "model_name": self.model_name,
            })

        if examples:
            dataset = SequenceDataset(examples)
            collate_fn = build_collate_fn(self.tokenizer)
            loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

            for batch in loader:
                batch.input_ids = batch.input_ids.to(self.device)
                batch.attention_mask = batch.attention_mask.to(self.device)
                batch.sequence_lengths = batch.sequence_lengths.to(self.device)

                bs = batch.input_ids.size(0)
                exp_ind = self._resolve_experiment_indicator(experiment_indicator, bs)

                output = self.model(
                    batch.input_ids,
                    batch.attention_mask,
                    batch.sequence_lengths,
                    experiment_indicator=exp_ind,
                )

                preds = output.prediction.squeeze(-1).cpu().numpy()
                for i, sid in enumerate(batch.sequence_ids):
                    status = "warning" if batch.warnings[i] else "ok"
                    rows.append({
                        "sequence_id": sid,
                        "original_sequence": batch.original_sequences[i],
                        "canonical_sequence": batch.canonical_sequences[i],
                        "sequence_length": batch.sequence_lengths[i].item(),
                        "predicted_mrl": float(preds[i]),
                        "status": status,
                        "warning": batch.warnings[i],
                        "checkpoint_path": self.checkpoint_path,
                        "model_name": self.model_name,
                    })

        df = pd.DataFrame(rows)
        if df.empty:
            df = pd.DataFrame(columns=[
                "sequence_id", "original_sequence", "canonical_sequence",
                "sequence_length", "predicted_mrl", "status", "warning",
                "checkpoint_path", "model_name",
            ])
        return df

    @torch.inference_mode()
    def embed_sequences(
        self, sequences: List[str], batch_size: int = 32, layer: str = "pooled"
    ) -> pd.DataFrame:
        examples, failed = prepare_examples(sequences, self.preprocessing_config)

        rows: List[Dict] = []
        for f in failed:
            rows.append({
                "sequence_id": f["sequence_id"],
                "original_sequence": f["original_sequence"],
                "canonical_sequence": "",
                "sequence_length": 0,
                "embedding": None,
                "embedding_dim": 0,
                "layer": layer,
                "status": "invalid_sequence",
                "warning": f["reason"],
            })

        if examples:
            dataset = SequenceDataset(examples)
            collate_fn = build_collate_fn(self.tokenizer)
            loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

            for batch in loader:
                batch.input_ids = batch.input_ids.to(self.device)
                batch.attention_mask = batch.attention_mask.to(self.device)
                batch.sequence_lengths = batch.sequence_lengths.to(self.device)

                embs = extract_embeddings(self.model, batch, layer)
                embs_np = embs.cpu().numpy()

                for i, sid in enumerate(batch.sequence_ids):
                    status = "warning" if batch.warnings[i] else "ok"
                    rows.append({
                        "sequence_id": sid,
                        "original_sequence": batch.original_sequences[i],
                        "canonical_sequence": batch.canonical_sequences[i],
                        "sequence_length": batch.sequence_lengths[i].item(),
                        "embedding": embs_np[i].tolist(),
                        "embedding_dim": embs_np[i].shape[0],
                        "layer": layer,
                        "status": status,
                        "warning": batch.warnings[i],
                    })

        return pd.DataFrame(rows)

    def predict_scores(
        self,
        sequences: List[str],
        batch_size: int = 32,
        experiment_indicator: Optional[List[float]] = None,
    ) -> np.ndarray:
        df = self.predict_sequences(
            sequences, batch_size=batch_size, experiment_indicator=experiment_indicator,
        )
        return df["predicted_mrl"].to_numpy()
