from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


def _get_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation: {name}")


class MLPRegressionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int = 1,
        activation: str = "relu",
        dropout: float = 0.1,
        experiment_indicator_dim: int = 0,
    ) -> None:
        super().__init__()
        self.use_experiment = experiment_indicator_dim > 0

        if self.use_experiment:
            self.experiment_dense = nn.Linear(experiment_indicator_dim, hidden_dims[0])

        self.linear = nn.Linear(input_dim, hidden_dims[0])
        self.act = _get_activation(activation)

        mid_layers: List[nn.Module] = []
        for i in range(len(hidden_dims) - 1):
            mid_layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
        self.mid = nn.Sequential(*mid_layers) if mid_layers else nn.Identity()

        self.drop = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dims[-1], output_dim)

    def forward(
        self, x: torch.Tensor, experiment_indicator: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.linear(x)
        if self.use_experiment and experiment_indicator is not None:
            h = h + self.experiment_dense(experiment_indicator)
        h = self.mid(h)
        h = self.act(h)
        h = self.drop(h)
        return self.output(h)
