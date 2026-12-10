from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utrinsight_clean.config import EncoderConfig


def _get_activation_fn(name: str):
    if name == "gelu":
        return F.gelu
    if name == "relu":
        return F.relu
    raise ValueError(f"Unknown activation: {name}")


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, pad_id: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


class PositionEmbedding(nn.Module):
    def __init__(self, max_positions: int, hidden_size: int, offset: int = 1) -> None:
        super().__init__()
        self.offset = offset
        self.embedding = nn.Embedding(max_positions + offset, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        positions = torch.arange(seq_len, device=input_ids.device) + self.offset
        return self.embedding(positions.unsqueeze(0))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        return torch.cat([freqs, freqs], dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple:
    q_embed = q * cos + _rotate_half(q) * sin
    k_embed = k * cos + _rotate_half(k) * sin
    return q_embed, k_embed


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout: float = 0.1,
        use_rotary: bool = False,
        use_bias_kv: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.hidden_size = hidden_size
        self.use_rotary = use_rotary
        assert hidden_size % num_heads == 0

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

        if use_rotary:
            self.rot_emb = RotaryEmbedding(self.head_dim)
        else:
            self.rot_emb = None

        if use_bias_kv:
            self.bias_k = nn.Parameter(torch.zeros(1, 1, hidden_size))
            self.bias_v = nn.Parameter(torch.zeros(1, 1, hidden_size))
        else:
            self.bias_k = None
            self.bias_v = None

    def forward(
        self, x: torch.Tensor, attention_mask: torch.BoolTensor
    ) -> torch.Tensor:
        B, L, H = x.shape

        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        if self.rot_emb is not None:
            freqs = self.rot_emb(L, x.device)
            cos = freqs.cos().unsqueeze(0).unsqueeze(0)
            sin = freqs.sin().unsqueeze(0).unsqueeze(0)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.bias_k is not None and self.bias_v is not None:
            bias_k = self.bias_k.view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
            bias_v = self.bias_v.view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
            bias_k = bias_k.expand(B, -1, -1, -1)
            bias_v = bias_v.expand(B, -1, -1, -1)
            k = torch.cat([k, bias_k], dim=2)
            v = torch.cat([v, bias_v], dim=2)
            if attention_mask is not None:
                extra = torch.ones(B, 1, device=attention_mask.device, dtype=torch.bool)
                attention_mask = torch.cat([attention_mask, extra], dim=1)

        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / scale

        if attention_mask is not None:
            kv_len = k.size(2)
            mask = attention_mask[:, :kv_len].unsqueeze(1).unsqueeze(2)
            attn_weights = attn_weights.masked_fill(~mask, float("-inf"))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, H)
        return self.out_proj(attn_output)


class FeedForwardNetwork(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        activation: str = "gelu",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)
        self.activation_fn = _get_activation_fn(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        activation: str = "gelu",
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        pre_layer_norm: bool = False,
        use_rotary: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(
            hidden_size, num_heads, attention_dropout, use_rotary=use_rotary
        )
        self.ffn = FeedForwardNetwork(hidden_size, intermediate_size, activation, dropout)
        self.self_attn_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.final_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)
        self.pre_layer_norm = pre_layer_norm

    def forward(
        self, x: torch.Tensor, attention_mask: torch.BoolTensor
    ) -> torch.Tensor:
        if self.pre_layer_norm:
            residual = x
            x = self.self_attn_layer_norm(x)
            x = self.self_attn(x, attention_mask)
            x = self.dropout(x)
            x = residual + x

            residual = x
            x = self.final_layer_norm(x)
            x = self.ffn(x)
            x = self.dropout(x)
            x = residual + x
        else:
            residual = x
            x = self.self_attn(x, attention_mask)
            x = self.dropout(x)
            x = residual + x
            x = self.self_attn_layer_norm(x)

            residual = x
            x = self.ffn(x)
            x = self.dropout(x)
            x = residual + x
            x = self.final_layer_norm(x)

        return x


class EncoderStack(nn.Module):
    def __init__(self, config: EncoderConfig, pad_id: int = 0, mask_idx: int = 2) -> None:
        super().__init__()
        self.config = config
        self.use_rotary = config.use_rotary
        self.token_dropout = config.token_dropout
        self.mask_idx = mask_idx

        self.embed_tokens = TokenEmbedding(
            config.hidden_size,
            config.hidden_size,
            pad_id,
        )

        if not self.use_rotary:
            offset = config.resolve_position_id_offset()
            self.position_embedding = PositionEmbedding(
                config.max_positions, config.hidden_size, offset
            )
        else:
            self.position_embedding = None

        self.embedding_scale = config.resolve_embedding_scale()
        self.emb_dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                intermediate_size=config.intermediate_size,
                activation=config.activation,
                dropout=config.dropout,
                attention_dropout=config.attention_dropout,
                layer_norm_eps=config.layer_norm_eps,
                pre_layer_norm=config.pre_layer_norm,
                use_rotary=config.use_rotary,
            )
            for _ in range(config.num_layers)
        ])

        self.emb_layer_norm_after = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )

        if config.use_rotary:
            self.contact_head = _ContactHead(config.num_attention_heads * config.num_layers)
            self.lm_head = _LMHead(config.hidden_size, config.hidden_size)
            self.supervised_linear = nn.Linear(config.hidden_size, 1)
            self.structure_linear = nn.Linear(config.hidden_size, 3)
            self.tie_lm_head_weight()

    def tie_lm_head_weight(self) -> None:
        """Share the output projection with the input embedding, as ESM-2 does.

        In ESM-2 ``lm_head.weight`` is not a parameter of its own: it is the
        token embedding matrix reused as the output projection.  Both the
        published UTR-Insight checkpoint and the UTR-LM checkpoint were trained
        that way, so an untied copy here would diverge from them as soon as the
        embedding is updated -- the masked-LM head would score a drifted
        encoder with a stale vocabulary projection.  Tying keeps the two in
        step, which is what pseudo-perplexity computed on our own checkpoint
        requires in order to mean the same thing as the published one.
        """
        self.lm_head.weight = self.embed_tokens.embedding.weight

    def lm_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Masked-LM logits over the vocabulary, shape (batch, length, vocab).

        ``forward`` returns hidden states only; this is the separate head the
        pretraining objective used and the only route to masked-LM
        probabilities.  Raises if the encoder was built without a head.
        """
        if not hasattr(self, "lm_head"):
            raise RuntimeError(
                "this encoder was built without an lm_head "
                "(use_rotary=False); masked-LM logits are unavailable"
            )
        return self.lm_head(hidden_states)

    def reinit_embed_tokens(self, vocab_size: int, pad_id: int = 0) -> None:
        self.embed_tokens = TokenEmbedding(vocab_size, self.config.hidden_size, pad_id)
        if hasattr(self, "lm_head"):
            self.lm_head = _LMHead(self.config.hidden_size, vocab_size)
            self.tie_lm_head_weight()

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.BoolTensor
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        x = x * self.embedding_scale

        if self.token_dropout:
            x.masked_fill_((input_ids == self.mask_idx).unsqueeze(-1), 0.0)
            mask_ratio_train = 0.15 * 0.8
            src_lengths = attention_mask.sum(-1)
            mask_ratio_observed = (
                (input_ids == self.mask_idx).sum(-1).to(x.dtype) / src_lengths
            )
            x = x * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]

        x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        if self.position_embedding is not None:
            x = x + self.position_embedding(input_ids)

        x = self.emb_dropout(x)

        for layer in self.layers:
            x = layer(x, attention_mask)

        x = self.emb_layer_norm_after(x)

        return x


class _ContactHead(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.regression = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.regression(x)


class _LMHead(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int = 10) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        # Replaced by the token embedding in EncoderStack.tie_lm_head_weight.
        self.weight = nn.Parameter(torch.zeros(vocab_size, hidden_size))
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dense(x)
        x = F.gelu(x)
        x = self.layer_norm(x)
        return F.linear(x, self.weight, self.bias)
