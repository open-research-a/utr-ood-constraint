from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import torch
from torch.utils.data import Dataset

from utrinsight_clean.config import PreprocessingConfig
from utrinsight_clean.preprocessing import preprocess_sequence
from utrinsight_clean.tokenization import Tokenizer

logger = logging.getLogger("utrinsight_clean")


@dataclass
class SequenceExample:
    sequence_id: str
    original_sequence: str
    canonical_sequence: str
    sequence_length: int
    warning: str = ""


@dataclass
class TokenizedBatch:
    sequence_ids: List[str]
    input_ids: torch.LongTensor
    attention_mask: torch.BoolTensor
    lengths: torch.LongTensor
    canonical_sequences: List[str]
    original_sequences: List[str]
    warnings: List[str]
    targets: Optional[torch.Tensor] = None
    sequence_lengths: Optional[torch.LongTensor] = None
    # One-hot over the source MPRA experiment, shape (batch, indicator_dim).
    # None when the dataset carries no experiment column.
    experiment_indicator: Optional[torch.Tensor] = None


class SequenceDataset(Dataset):
    def __init__(
        self,
        examples: List[SequenceExample],
        targets: Optional[List[float]] = None,
        experiment_indicators: Optional[List[List[float]]] = None,
    ) -> None:
        self.examples = examples
        self.targets = targets
        self.experiment_indicators = experiment_indicators

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        item = {
            "sequence_id": ex.sequence_id,
            "original_sequence": ex.original_sequence,
            "canonical_sequence": ex.canonical_sequence,
            "sequence_length": ex.sequence_length,
            "warning": ex.warning,
        }
        if self.targets is not None:
            item["target"] = self.targets[idx]
        if self.experiment_indicators is not None:
            item["experiment_indicator"] = self.experiment_indicators[idx]
        return item


def build_collate_fn(tokenizer: Tokenizer):
    def collate_fn(batch: List[dict]) -> TokenizedBatch:
        canonical_seqs = [item["canonical_sequence"] for item in batch]
        input_ids, attention_mask, lengths = tokenizer.batch_encode(canonical_seqs)

        seq_lengths = torch.tensor(
            [item["sequence_length"] for item in batch], dtype=torch.long
        )

        targets = None
        if "target" in batch[0]:
            targets = torch.tensor(
                [item["target"] for item in batch], dtype=torch.float32
            )

        experiment_indicator = None
        if "experiment_indicator" in batch[0]:
            experiment_indicator = torch.tensor(
                [item["experiment_indicator"] for item in batch], dtype=torch.float32
            )

        return TokenizedBatch(
            sequence_ids=[item["sequence_id"] for item in batch],
            input_ids=input_ids,
            attention_mask=attention_mask,
            lengths=lengths,
            canonical_sequences=canonical_seqs,
            original_sequences=[item["original_sequence"] for item in batch],
            warnings=[item["warning"] for item in batch],
            targets=targets,
            sequence_lengths=seq_lengths,
            experiment_indicator=experiment_indicator,
        )

    return collate_fn


def prepare_examples(
    sequences: List[str],
    config: PreprocessingConfig,
    sequence_ids: Optional[List[str]] = None,
) -> tuple:
    examples: List[SequenceExample] = []
    failed: List[dict] = []

    for i, raw_seq in enumerate(sequences):
        sid = sequence_ids[i] if sequence_ids else str(i)
        try:
            original, cleaned, canonical, warns = preprocess_sequence(raw_seq, config)
            if not canonical:
                failed.append({
                    "sequence_id": sid,
                    "original_sequence": raw_seq,
                    "reason": "; ".join(warns),
                })
                continue
            examples.append(SequenceExample(
                sequence_id=sid,
                original_sequence=original,
                canonical_sequence=canonical,
                sequence_length=len(canonical),
                warning="; ".join(warns),
            ))
        except Exception as e:
            failed.append({
                "sequence_id": sid,
                "original_sequence": raw_seq,
                "reason": str(e),
            })

    return examples, failed
