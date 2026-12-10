from __future__ import annotations

import torch

from utrinsight_clean.data import TokenizedBatch
from utrinsight_clean.model import UTRInsightModel


def extract_embeddings(
    model: UTRInsightModel,
    batch: TokenizedBatch,
    layer: str,
) -> torch.Tensor:
    output = model(
        batch.input_ids,
        batch.attention_mask,
        batch.sequence_lengths,
        return_hidden_states=True,
        return_embedding=True,
    )

    if layer == "encoder_mean":
        mask = batch.attention_mask.unsqueeze(-1).float()
        summed = (output.encoder_hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts

    if layer == "encoder_cls":
        return output.encoder_hidden_states[:, 0, :]

    if layer == "decoder_mean":
        mask = batch.attention_mask.unsqueeze(-1).float()
        summed = (output.decoder_hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts

    if layer in ("pooled", "head_input"):
        return output.pooled_embedding

    raise ValueError(f"Unknown embedding layer: {layer}")
