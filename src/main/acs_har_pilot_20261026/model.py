"""Dense temporal adaptation of the author's PConv/Bi-GRU classifier."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from upstream_backbone_port import build_ACS_HAR


def interpolation_matrix(source: int, target: int) -> torch.Tensor:
    positions = np.clip((np.arange(target) + .5) * source / target - .5, 0, source - 1)
    lo = np.floor(positions).astype(int)
    hi = np.minimum(lo + 1, source - 1)
    fraction = positions - lo
    matrix = np.zeros((source, target), dtype=np.float32)
    matrix[lo, np.arange(target)] += 1 - fraction
    matrix[hi, np.arange(target)] += fraction
    return torch.from_numpy(matrix)


class DenseACSHAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = build_ACS_HAR(
            in_chans=6, embed_dim=40, depths=[1, 2, 8, 2], mlp_ratio=2., n_div=4,
            feature_dim=128, drop_path_rate=0., hidden_num=64, act_layer='GELU',
        ).build(4)
        # Retain the author's projection and classifier, remove only temporal pooling.
        self.backbone.fc = nn.Sequential(*list(self.backbone.fc.children())[1:])
        self.register_buffer('upsampling', interpolation_matrix(97, 400))

    def encode(self, x):
        b = self.backbone
        x = b.stages(b.patch_embed(x))
        x = b.GRU_attention(x.transpose(1, 2)).transpose(1, 2)
        x = b.fc(x)
        assert x.shape[-1] == 97
        return (x @ self.upsampling).transpose(1, 2)

    def forward(self, x):
        return self.backbone.head(self.encode(x)).transpose(1, 2)
