"""GRU classifier over skeleton sequences (pose branch, sequence variant)."""

from __future__ import annotations

import torch
from torch import nn

from services.inference.skeleton import FRAME_FEATURES


class SkeletonGRU(nn.Module):
    def __init__(self, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(FRAME_FEATURES)
        self.gru = nn.GRU(FRAME_FEATURES, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) -> logits (B,)."""
        _, h = self.gru(self.input_norm(x))
        return self.head(h[-1]).squeeze(-1)
