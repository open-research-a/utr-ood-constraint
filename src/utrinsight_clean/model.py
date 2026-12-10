from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from utrinsight_clean.config import ModelConfig
from utrinsight_clean.convformer import ConvFormerDecoder
from utrinsight_clean.encoder import EncoderStack
from utrinsight_clean.frame_pooling import FramePooling
from utrinsight_clean.heads import MLPRegressionHead


@dataclass
class ModelOutput:
    prediction: torch.Tensor
    encoder_hidden_states: Optional[torch.Tensor] = None
    decoder_hidden_states: Optional[torch.Tensor] = None
    pooled_embedding: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None


class UTRInsightModel(nn.Module):
    def __init__(self, config: ModelConfig, pad_id: int = 0, mask_idx: int = 2) -> None:
        super().__init__()
        self.config = config

        self.encoder = EncoderStack(config.encoder, pad_id=pad_id, mask_idx=mask_idx)
        self.encoder.reinit_embed_tokens(config.vocab_size, pad_id)

        self.convformer = ConvFormerDecoder(config)

        self.frame_pooling = FramePooling(
            hidden_size=config.hidden_size,
            reverse=config.frame_pooling_reverse,
            pooling_modes=config.frame_pooling_modes,
        )

        exp_dim = config.experiment_indicator_dim if config.use_experiment_indicator else 0
        self.head = MLPRegressionHead(
            input_dim=self.frame_pooling.output_dim,
            hidden_dims=config.mlp_hidden_dims,
            output_dim=config.output_dim,
            activation=config.activation,
            dropout=config.dropout,
            experiment_indicator_dim=exp_dim,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.BoolTensor,
        sequence_lengths: torch.LongTensor,
        return_hidden_states: bool = False,
        return_embedding: bool = False,
        experiment_indicator: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        encoder_out = self.encoder(input_ids, attention_mask)
        # Strip CLS (pos 0) and EOS (last pos) before ConvFormer
        stripped = encoder_out[:, 1:-1, :]
        stripped_mask = attention_mask[:, 1:-1]
        decoder_out = self.convformer(stripped, stripped_mask)
        pooled = self.frame_pooling(decoder_out, stripped_mask, sequence_lengths)
        prediction = self.head(pooled, experiment_indicator=experiment_indicator)

        return ModelOutput(
            prediction=prediction,
            encoder_hidden_states=encoder_out if return_hidden_states else None,
            decoder_hidden_states=decoder_out if return_hidden_states else None,
            pooled_embedding=pooled if return_embedding else None,
            attention_mask=attention_mask if return_hidden_states else None,
        )
