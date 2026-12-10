from __future__ import annotations

import torch
import torch.nn as nn

from utrinsight_clean.config import ModelConfig
from utrinsight_clean.encoder import MultiHeadSelfAttention, _get_activation_fn


class _ConvFormerFFN(nn.Module):
    """FFN for ConvFormer: fc1 → activation → fc2 → dropout (spec Section 4)."""

    def __init__(
        self, hidden_size: int, intermediate_size: int, activation: str, dropout: float
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)
        self.activation_fn = _get_activation_fn(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation_fn(self.fc1(x))
        x = self.dropout(self.fc2(x))
        return x


class ConvFormerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kernel_size: int,
        intermediate_size: int,
        activation: str = "gelu",
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        use_deconv: bool = False,
        use_bias_kv: bool = False,
        ln_position: str = "post_conv",
    ) -> None:
        super().__init__()
        self.ln_position = ln_position
        self.conv = nn.Conv1d(
            hidden_size, hidden_size, kernel_size, padding=kernel_size // 2
        )

        self.use_deconv = use_deconv
        if use_deconv:
            self.deconv = nn.ConvTranspose1d(
                hidden_size, hidden_size, kernel_size, padding=kernel_size // 2
            )

        self.self_attn = MultiHeadSelfAttention(
            hidden_size, num_heads, attention_dropout, use_bias_kv=use_bias_kv
        )
        self.self_attn_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.final_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.ffn = _ConvFormerFFN(hidden_size, intermediate_size, activation, dropout)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.BoolTensor
    ) -> torch.Tensor:
        residual = x
        mask_float = attention_mask.unsqueeze(-1).float()

        if self.ln_position == "pre_conv":
            x = self.self_attn_layer_norm(x)
            x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
            x_conv = x_conv[:, :residual.size(1), :] * mask_float
        else:
            x_conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
            x_conv = x_conv[:, :residual.size(1), :] * mask_float
            x_conv = self.self_attn_layer_norm(x_conv)

        x_attn = self.self_attn(x_conv, attention_mask)

        if self.use_deconv:
            x_attn = self.deconv(x_attn.transpose(1, 2)).transpose(1, 2)
            x_attn = x_attn[:, :residual.size(1), :] * mask_float

        x = residual + x_attn

        residual = x
        x = self.final_layer_norm(x)
        x = residual + self.ffn(x)

        return x


class ConvFormerDecoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        enc = config.encoder
        intermediate = enc.intermediate_size
        self.behavior = config.decoder_behavior

        self.blocks = nn.ModuleList([
            ConvFormerBlock(
                hidden_size=config.hidden_size,
                num_heads=enc.num_attention_heads,
                kernel_size=k,
                intermediate_size=intermediate,
                activation=enc.activation,
                dropout=config.dropout,
                attention_dropout=enc.attention_dropout,
                layer_norm_eps=enc.layer_norm_eps,
                use_deconv=config.use_deconv,
                use_bias_kv=config.use_bias_kv,
                ln_position=config.convformer_ln_position,
            )
            for k in config.conv_kernel_sizes
        ])

    def forward(
        self, x: torch.Tensor, attention_mask: torch.BoolTensor
    ) -> torch.Tensor:
        if self.behavior == "final_block_only":
            for block in self.blocks:
                _ = block(x, attention_mask)
            return self.blocks[-1](x, attention_mask)

        for block in self.blocks:
            x = block(x, attention_mask)
        return x
