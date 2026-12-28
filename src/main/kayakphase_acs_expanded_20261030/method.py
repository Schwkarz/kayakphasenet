"""Confidence thresholds, geometry-aligned augmentation, and ACS-HAR losses."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
import torch
from torch.nn import functional as F


def scaling(x, generator, sigma=.1):
    factors = generator.normal(1., sigma, (len(x), x.shape[1], 1)).astype(np.float32)
    return x * factors


def strong_view(x, generator, sigma=.15):
    """All axes share the same monotone temporal map; map[t] is source time."""
    n, channels, length = x.shape
    knots = np.linspace(0, length - 1, 6)
    time = np.arange(length)
    magnitude = CubicSpline(knots, generator.normal(1., sigma, (n, channels, 6)), axis=-1)(time)
    speed = np.exp(CubicSpline(knots, generator.normal(0., sigma, (n, 6)), axis=-1)(time))
    mapping = np.cumsum(speed, axis=1)
    mapping -= mapping[:, :1]
    mapping *= (length - 1) / mapping[:, -1:]
    value = scaling(x * magnitude.astype(np.float32), generator)
    warped = np.stack([np.stack([np.interp(mapping[i], time, value[i, c])
                                for c in range(channels)]) for i in range(n)]).astype(np.float32)
    assert np.all(np.diff(mapping, axis=1) > 0)
    return warped, mapping.astype(np.float32)


@torch.no_grad()
def warp_probabilities(probabilities, mapping):
    # Input [B,T,K]; identical map to the strong signal prevents boundary mismatch.
    position = torch.as_tensor(mapping, device=probabilities.device)
    lo = position.floor().long().clamp(0, probabilities.shape[1] - 1)
    hi = (lo + 1).clamp(max=probabilities.shape[1] - 1)
    fraction = (position - lo).unsqueeze(-1)
    indices = lo.unsqueeze(-1).expand(-1, -1, probabilities.shape[-1])
    upper = hi.unsqueeze(-1).expand_as(indices)
    return probabilities.gather(1, indices) * (1 - fraction) + probabilities.gather(1, upper) * fraction


class ConfidenceState:
    def __init__(self, device, momentum=.99, initial_threshold=.9, minimum_threshold=.9):
        self.global_threshold = torch.tensor(initial_threshold, device=device)
        self.class_mean = torch.full((4,), .25, device=device)
        self.momentum = momentum
        self.minimum_threshold = minimum_threshold

    @torch.no_grad()
    def update(self, weak_probabilities):
        m = self.momentum
        self.global_threshold.mul_(m).add_(weak_probabilities.max(-1).values.mean() * (1 - m))
        self.class_mean.mul_(m).add_(weak_probabilities.mean((0, 1)) * (1 - m))

    def thresholds(self):
        dynamic = self.global_threshold * self.class_mean / self.class_mean.max()
        return dynamic.clamp_min(self.minimum_threshold)

    def state_dict(self):
        return {'global_threshold': self.global_threshold.detach().cpu(),
                'class_mean': self.class_mean.detach().cpu(), 'momentum': self.momentum,
                'minimum_threshold': self.minimum_threshold}


def unsupervised_weight(step, steps_per_epoch, warmup_epochs=2, ramp_epochs=3):
    """Zero-based update index; warmup is inside the fixed total update budget."""
    warmup_steps = warmup_epochs * steps_per_epoch
    return min(1., max(0., (step - warmup_steps + 1) / (ramp_epochs * steps_per_epoch)))


def unsupervised_losses(strong_logits, aligned_probabilities, state):
    confidence, pseudo = aligned_probabilities.max(-1)
    mask = confidence >= state.thresholds()[pseudo]
    flat = strong_logits.transpose(1, 2).reshape(-1, 4)
    per_point = F.cross_entropy(flat, pseudo.reshape(-1), reduction='none').reshape_as(mask)
    consistency = (per_point * mask).mean()  # Entire batch/point denominator.
    # Author code focal formulation: alpha=2, gamma=.25, focalize masked mean CE.
    if mask.any():
        selected_ce = per_point[mask].mean()
        focal = 2. * (1. - torch.exp(-selected_ce)).pow(.25) * selected_ce
    else:
        focal = strong_logits.sum() * 0.
    return consistency, focal, mask, pseudo
