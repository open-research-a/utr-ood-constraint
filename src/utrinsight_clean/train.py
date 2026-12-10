from __future__ import annotations

import csv
import json
import logging
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utrinsight_clean.config import AppConfig
from utrinsight_clean.data import (
    SequenceDataset,
    TokenizedBatch,
    build_collate_fn,
    prepare_examples,
)
from utrinsight_clean.metrics import compute_all_metrics
from utrinsight_clean.model import UTRInsightModel
from utrinsight_clean.tokenization import Tokenizer

logger = logging.getLogger("utrinsight_clean")


class Trainer:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self) -> Path:
        cfg = self.config
        output_dir = Path(cfg.project.output_dir)
        self._setup_output_dir(output_dir)
        self._setup_seed(cfg.project.seed)
        cfg.save_resolved(output_dir / "config.resolved.toml")

        log_handler = logging.FileHandler(output_dir / "train.log")
        log_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        )
        logger.addHandler(log_handler)

        tokenizer = Tokenizer(cfg.tokenizer)
        model = UTRInsightModel(cfg.model, pad_id=tokenizer.pad_id, mask_idx=tokenizer.mask_id)

        if cfg.checkpoint.init_encoder_checkpoint:
            self._warm_start_encoder(model.encoder, cfg.checkpoint)

        model.to(self.device)
        logger.info(
            "Model parameters: %d, Trainable: %d",
            sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad),
        )

        train_loader, valid_loader = self._build_dataloaders(tokenizer)
        optimizer = self._build_optimizer(model)
        loss_fn = self._build_loss_fn()

        metrics_path = output_dir / "metrics.csv"
        metrics_fields = [
            "epoch", "train_loss", "valid_loss", "valid_r2", "valid_pearson",
            "valid_spearman", "valid_rmse", "valid_mae", "learning_rate", "best_so_far",
        ]
        with open(metrics_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics_fields)
            writer.writeheader()

        best_metric = float("-inf")
        best_epoch = -1

        for epoch in range(cfg.training.epochs):
            self._apply_freeze_policy(model, epoch)
            train_loss = self._train_one_epoch(model, train_loader, optimizer, loss_fn)
            valid_metrics, valid_preds, valid_targets = self._evaluate(
                model, valid_loader, loss_fn
            )

            lr = optimizer.param_groups[0]["lr"]
            current_r2 = valid_metrics["r2"]
            is_best = (
                best_epoch < 0
                or (math.isfinite(current_r2) and current_r2 > best_metric)
            )
            if is_best:
                best_metric = valid_metrics["r2"]
                best_epoch = epoch
                self._save_checkpoint(
                    output_dir / "checkpoints" / "best.pt",
                    model, optimizer, epoch, valid_metrics, best_metric,
                )

            if cfg.training.save_last:
                self._save_checkpoint(
                    output_dir / "checkpoints" / "last.pt",
                    model, optimizer, epoch, valid_metrics, best_metric,
                )

            row = {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "valid_loss": f"{valid_metrics.get('loss', 0):.6f}",
                "valid_r2": f"{valid_metrics['r2']:.6f}",
                "valid_pearson": f"{valid_metrics['pearson']:.6f}",
                "valid_spearman": f"{valid_metrics['spearman']:.6f}",
                "valid_rmse": f"{valid_metrics['rmse']:.6f}",
                "valid_mae": f"{valid_metrics['mae']:.6f}",
                "learning_rate": f"{lr:.8f}",
                "best_so_far": str(is_best),
            }
            with open(metrics_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=metrics_fields)
                writer.writerow(row)

            if epoch % max(1, cfg.training.eval_every_epochs) == 0:
                logger.info(
                    "Epoch %d: train_loss=%.4f valid_r2=%.4f best_r2=%.4f%s",
                    epoch, train_loss, valid_metrics["r2"], best_metric,
                    " *" if is_best else "",
                )

        self._generate_reports(output_dir, best_metric, best_epoch)
        logger.removeHandler(log_handler)
        log_handler.close()

        return output_dir

    def _warm_start_encoder(self, encoder: nn.Module, ckpt_cfg) -> None:
        """Initialise the encoder from another checkpoint, and verify it took.

        ``load_state_dict(strict=False)`` reports mismatched names but does not
        fail, so a checkpoint written under different parameter names loads
        almost nothing and leaves the encoder random. That is indistinguishable
        from a successful warm-start in the training log, so the coverage is
        measured here and anything below the configured floor is an error.
        """
        import yaml

        from utrinsight_clean.weights import load_weights

        mapping = None
        if ckpt_cfg.init_encoder_weight_mapping:
            with open(ckpt_cfg.init_encoder_weight_mapping) as f:
                mapping = yaml.safe_load(f)
            logger.info(
                "Encoder weight mapping: %s (%d entries)",
                ckpt_cfg.init_encoder_weight_mapping,
                len(mapping),
            )

        before = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
        load_weights(
            encoder,
            ckpt_cfg.init_encoder_checkpoint,
            weight_mapping=mapping,
            strict=False,
            map_location="cpu",
        )
        after = encoder.state_dict()

        changed = [k for k, v in after.items() if not torch.equal(v, before[k])]
        n_total = sum(v.numel() for v in after.values())
        n_changed = sum(after[k].numel() for k in changed)
        coverage = n_changed / n_total if n_total else 0.0
        logger.info(
            "Warm-start from %s: %d/%d tensors changed, %d/%d elements (%.1f%%)",
            ckpt_cfg.init_encoder_checkpoint,
            len(changed), len(after), n_changed, n_total, 100 * coverage,
        )
        if coverage < ckpt_cfg.init_encoder_min_coverage:
            untouched = sorted(set(after) - set(changed))
            raise RuntimeError(
                f"Encoder warm-start covered only {100 * coverage:.1f}% of tensor "
                f"elements, below the required "
                f"{100 * ckpt_cfg.init_encoder_min_coverage:.1f}%. The checkpoint's "
                f"parameter names likely differ from this package's; supply "
                f"[checkpoint].init_encoder_weight_mapping. Untouched tensors: "
                f"{untouched[:10]}{' ...' if len(untouched) > 10 else ''}"
            )

    def _setup_output_dir(self, output_dir: Path) -> None:
        for sub in ["checkpoints", "predictions", "reports", "clean_room_snapshot"]:
            (output_dir / sub).mkdir(parents=True, exist_ok=True)

    def _setup_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _build_dataloaders(
        self, tokenizer: Tokenizer
    ) -> Tuple[DataLoader, DataLoader]:
        cfg = self.config

        train_df = pd.read_csv(cfg.data.train_csv)
        valid_df = pd.read_csv(cfg.data.valid_csv)

        train_df = train_df.dropna(subset=[cfg.data.target_column])
        valid_df = valid_df.dropna(subset=[cfg.data.target_column])

        if len(train_df) < len(pd.read_csv(cfg.data.train_csv)):
            logger.warning(
                "Dropped %d rows with missing target",
                len(pd.read_csv(cfg.data.train_csv)) - len(train_df),
            )

        train_examples, train_failed = prepare_examples(
            train_df[cfg.data.sequence_column].tolist(),
            cfg.preprocessing,
            sequence_ids=train_df[cfg.data.id_column].astype(str).tolist()
            if cfg.data.id_column in train_df.columns
            else None,
        )
        valid_examples, valid_failed = prepare_examples(
            valid_df[cfg.data.sequence_column].tolist(),
            cfg.preprocessing,
            sequence_ids=valid_df[cfg.data.id_column].astype(str).tolist()
            if cfg.data.id_column in valid_df.columns
            else None,
        )

        if train_failed:
            logger.warning("Failed to preprocess %d training sequences", len(train_failed))
        if valid_failed:
            logger.warning("Failed to preprocess %d validation sequences", len(valid_failed))

        train_ids = {ex.sequence_id for ex in train_examples}
        valid_ids = {ex.sequence_id for ex in valid_examples}

        train_targets = self._extract_targets(train_df, cfg, train_ids)
        valid_targets = self._extract_targets(valid_df, cfg, valid_ids)

        collate_fn = build_collate_fn(tokenizer)

        train_ei = self._extract_experiment_indicators(train_df, cfg, train_ids)
        valid_ei = self._extract_experiment_indicators(valid_df, cfg, valid_ids)

        train_dataset = SequenceDataset(train_examples, train_targets, train_ei)
        valid_dataset = SequenceDataset(valid_examples, valid_targets, valid_ei)

        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=cfg.training.num_workers,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=cfg.training.num_workers,
        )

        return train_loader, valid_loader

    def _extract_targets(
        self, df: pd.DataFrame, cfg: AppConfig, valid_ids: set
    ) -> List[float]:
        targets = []
        id_col = cfg.data.id_column if cfg.data.id_column in df.columns else None
        for i, row in df.iterrows():
            sid = str(row[id_col]) if id_col else str(i)
            if sid in valid_ids:
                targets.append(float(row[cfg.data.target_column]))
        return targets

    def _extract_experiment_indicators(
        self, df: pd.DataFrame, cfg: AppConfig, valid_ids: set
    ) -> Optional[List[List[float]]]:
        """Per-row one-hot over the source MPRA experiment, or None.

        The published head conditions on which MPRA experiment a sequence came
        from, and the two experiments sit about 1.2 MRL apart, so training
        without it forces the model to average them. Absence of the column
        while the head expects one is an error rather than a silent fallback.
        """
        col = cfg.data.experiment_indicator_column
        wants = cfg.model.use_experiment_indicator
        if not col:
            if wants:
                raise RuntimeError(
                    "model.use_experiment_indicator is set but "
                    "data.experiment_indicator_column is empty; the head's "
                    "experiment branch would never be trained."
                )
            return None
        if col not in df.columns:
            raise RuntimeError(f"experiment indicator column {col!r} not in {list(df.columns)}")
        if not wants:
            logger.warning(
                "data.experiment_indicator_column is set but "
                "model.use_experiment_indicator is false; the indicator is ignored."
            )

        dim = cfg.model.experiment_indicator_dim
        id_col = cfg.data.id_column if cfg.data.id_column in df.columns else None
        out: List[List[float]] = []
        for i, row in df.iterrows():
            sid = str(row[id_col]) if id_col else str(i)
            if sid not in valid_ids:
                continue
            vec = [float(x) for x in str(row[col]).split(",")]
            if len(vec) != dim:
                raise RuntimeError(
                    f"row {sid}: experiment indicator {row[col]!r} has {len(vec)} "
                    f"values, expected model.experiment_indicator_dim={dim}"
                )
            out.append(vec)
        logger.info("Experiment indicators from column %r: %d rows, dim %d", col, len(out), dim)
        return out

    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        cfg = self.config.training
        if cfg.optimizer.lower() == "sgd":
            return torch.optim.SGD(
                model.parameters(),
                lr=cfg.learning_rate,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
            )
        elif cfg.optimizer.lower() == "adam":
            return torch.optim.Adam(
                model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    def _build_loss_fn(self) -> nn.Module:
        cfg = self.config.training
        if cfg.loss == "huber":
            return nn.HuberLoss(delta=cfg.huber_delta)
        if cfg.loss == "mse":
            return nn.MSELoss()
        if cfg.loss == "l1":
            return nn.L1Loss()
        raise ValueError(f"Unknown loss: {cfg.loss}")

    def _apply_freeze_policy(self, model: UTRInsightModel, epoch: int) -> None:
        policy = self.config.training.freeze_policy

        if policy == "train_all":
            model.requires_grad_(True)
        elif policy == "freeze_encoder":
            model.requires_grad_(True)
            model.encoder.requires_grad_(False)
        elif policy == "freeze_encoder_n_epochs":
            n = self.config.training.freeze_encoder_n_epochs
            model.requires_grad_(True)
            if epoch < n:
                model.encoder.requires_grad_(False)
        elif policy == "head_only":
            model.requires_grad_(False)
            model.head.requires_grad_(True)

    def _train_one_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
    ) -> float:
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in loader:
            batch: TokenizedBatch
            input_ids = batch.input_ids.to(self.device)
            attention_mask = batch.attention_mask.to(self.device)
            seq_lengths = batch.sequence_lengths.to(self.device)
            targets = batch.targets.to(self.device)
            exp_ind = (
                batch.experiment_indicator.to(self.device)
                if batch.experiment_indicator is not None
                else None
            )

            optimizer.zero_grad()
            output = model(
                input_ids, attention_mask, seq_lengths, experiment_indicator=exp_ind
            )
            loss = loss_fn(output.prediction.squeeze(-1), targets)
            loss.backward()

            clip = self.config.training.gradient_clip_norm
            if clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), clip)

            optimizer.step()
            total_loss += loss.item() * len(targets)
            total_samples += len(targets)

        return total_loss / max(total_samples, 1)

    @torch.inference_mode()
    def _evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        loss_fn: nn.Module,
    ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        model.eval()
        all_preds = []
        all_targets = []
        total_loss = 0.0
        total_samples = 0

        for batch in loader:
            batch: TokenizedBatch
            input_ids = batch.input_ids.to(self.device)
            attention_mask = batch.attention_mask.to(self.device)
            seq_lengths = batch.sequence_lengths.to(self.device)
            targets = batch.targets.to(self.device)

            exp_ind = (
                batch.experiment_indicator.to(self.device)
                if batch.experiment_indicator is not None
                else None
            )
            output = model(
                input_ids, attention_mask, seq_lengths, experiment_indicator=exp_ind
            )
            loss = loss_fn(output.prediction.squeeze(-1), targets)

            all_preds.append(output.prediction.squeeze(-1).cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            total_loss += loss.item() * len(targets)
            total_samples += len(targets)

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)
        metrics = compute_all_metrics(y_true, y_pred, self.config.training.huber_delta)
        metrics["loss"] = total_loss / max(total_samples, 1)
        return metrics, y_pred, y_true

    def _save_checkpoint(
        self,
        path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        best_metric: float,
    ) -> None:
        ckpt = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": None,
            "config": self.config.to_dict(),
            "tokenizer_config": self.config.tokenizer.model_dump(),
            "target_transform": None,
            "epoch": epoch,
            "metrics": metrics,
            "best_metric": best_metric,
            "data_manifest": {
                "train_csv": self.config.data.train_csv,
                "valid_csv": self.config.data.valid_csv,
                "sequence_column": self.config.data.sequence_column,
                "target_column": self.config.data.target_column,
            },
            "software_versions": {
                "python": sys.version,
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "clean_room": {
                "esm_dependency": False,
                "utrlm_code_referenced": False,
            },
        }
        torch.save(ckpt, str(path))

    def _generate_reports(
        self, output_dir: Path, best_metric: float, best_epoch: int
    ) -> None:
        summary = {
            "best_r2": best_metric,
            "best_epoch": best_epoch,
            "total_epochs": self.config.training.epochs,
            "optimizer": self.config.training.optimizer,
            "learning_rate": self.config.training.learning_rate,
            "loss": self.config.training.loss,
        }
        with open(output_dir / "reports" / "metrics_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        model_summary = (
            f"Task: {self.config.model.task}\n"
            f"Encoder layers: {self.config.model.encoder.num_layers}\n"
            f"Hidden size: {self.config.model.hidden_size}\n"
            f"ConvFormer kernels: {self.config.model.conv_kernel_sizes}\n"
            f"MLP dims: {self.config.model.mlp_hidden_dims}\n"
        )
        (output_dir / "reports" / "model_summary.txt").write_text(model_summary)
