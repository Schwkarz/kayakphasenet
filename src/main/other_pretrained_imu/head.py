"""E2: temporal readout over frozen SLIP tokens. No Adapter, no extra loss."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(256, 256, 3, padding=d, dilation=d),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Conv1d(256, 256, 3, padding=d, dilation=d),
            nn.GroupNorm(8, 256),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class FrozenTokenTCN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Conv1d(dim, 256, 1)
        self.blocks = nn.Sequential(*[Block(d) for d in [1, 2, 4, 8]])
        self.head = nn.Conv1d(256, 4, 1)
        # Fixed interpolation matrix: same half-pixel linear mapping, deterministic GEMM backward.
        matrix = F.interpolate(
            torch.eye(50).unsqueeze(1), size=400, mode="linear", align_corners=False
        ).squeeze(1)
        self.register_buffer("upsample_matrix", matrix, persistent=False)

    def forward(self, x):
        h = self.blocks(self.proj(self.norm(x.transpose(1, 2)).transpose(1, 2)))
        return self.head(h) @ self.upsample_matrix
