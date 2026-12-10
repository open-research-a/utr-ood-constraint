from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class FramePooling(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        reverse: bool = True,
        pooling_modes: List[str] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.reverse = reverse
        self.pooling_modes = pooling_modes or ["max", "mean"]
        self.output_dim = 3 * len(self.pooling_modes) * hidden_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.BoolTensor,
        sequence_lengths: torch.LongTensor,
    ) -> torch.Tensor:
        """Frame pooling over the full tensor (including padding positions).

        Flip is applied to the entire tensor. Max pooling includes all positions
        (no masking). Mean pooling uses the un-flipped attention_mask.
        """
        if self.reverse:
            hidden_states = hidden_states.flip(1)
            # attention_mask intentionally NOT flipped

        frame_pooled = []
        for offset in range(3):
            frame_tokens = hidden_states[:, offset::3, :]
            frame_mask = attention_mask[:, offset::3]

            for mode in self.pooling_modes:
                if mode == "max":
                    pooled = frame_tokens.max(dim=1).values
                elif mode == "mean":
                    valid = frame_mask.unsqueeze(-1).float()
                    count = valid.sum(dim=1).clamp(min=1)
                    pooled = (frame_tokens * valid).sum(dim=1) / count
                frame_pooled.append(pooled)

        return torch.cat(frame_pooled, dim=1)
