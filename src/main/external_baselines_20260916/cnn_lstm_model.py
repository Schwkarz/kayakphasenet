"""Dense DeepConvLSTM-style baseline for four-second six-axis IMU windows."""
from __future__ import annotations

import torch
from torch import nn


class DenseCNNLSTM(nn.Module):
    """Four same-length temporal convolutions followed by a two-layer LSTM."""

    def __init__(self, hidden_size: int, dropout: float = 0.5):
        super().__init__()
        if hidden_size not in (64, 128):
            raise ValueError(f"Unsupported hidden size: {hidden_size}")
        layers = []
        in_channels = 6
        for _ in range(4):
            layers.extend([
                nn.Conv1d(in_channels, 64, kernel_size=5, stride=1, padding=2),
                nn.ReLU(inplace=False),
            ])
            in_channels = 64
        self.convolutions = nn.Sequential(*layers)
        self.recurrent = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
            dropout=dropout,
        )
        self.output_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 4)
        self.hidden_size = hidden_size

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        features = self.convolutions(x).transpose(1, 2)
        encoded, _ = self.recurrent(features)
        return encoded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(x)
        logits = self.classifier(self.output_dropout(encoded))
        return logits.transpose(1, 2)


def parameter_count(hidden_size: int) -> int:
    return sum(p.numel() for p in DenseCNNLSTM(hidden_size).parameters())
