"""Small engineering candidates for KayakPhaseNet, not the original ACS-HAR.

Inputs are frozen SLIP features [B, 768, 50] and already normalized raw IMU
[B, 6, 400].  No normalization, feature extraction, data selection, or training
schedule is hidden in this module.  ``base_factory`` must construct the original
FrozenTokenTCN.  It is called before any additional randomly initialized layer.
"""
from __future__ import annotations

import copy
import io
from typing import Callable, Optional

import numpy as np
from scipy.interpolate import CubicSpline
import torch
from torch import nn
from torch.nn import functional as F


class RawResidualBlock(nn.Module):
    def __init__(self, dilation: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(32, 32, 5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Dropout(.1),
            nn.Conv1d(32, 32, 5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(4, 32),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class PhaseModel(nn.Module):
    """Unified wrapper; original head lives at ``model.base``.

    ``base`` mode has exactly the original trainable parameters and logits.
    ``detail`` adds a 100 Hz residual branch whose final layer starts at zero.
    The original unwrapped state dictionary can be imported with
    ``load_base_state_dict``; full candidate checkpoints use ordinary
    ``load_state_dict`` and include the ``base.`` prefix.
    """
    def __init__(self, base: nn.Module, mode: str = "base"):
        super().__init__()
        if mode not in ("base", "detail"):
            raise ValueError("mode must be 'base' or 'detail'")
        self.base = base
        self.mode = mode
        if mode == "detail":
            self.raw_features = nn.Sequential(
                nn.Conv1d(6, 32, 7, padding=3),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                RawResidualBlock(1),
                RawResidualBlock(2),
            )
            self.raw_head = nn.Conv1d(32, 4, 1)
            nn.init.zeros_(self.raw_head.weight)
            nn.init.zeros_(self.raw_head.bias)

    def load_base_state_dict(self, state_dict, strict: bool = True):
        return self.base.load_state_dict(state_dict, strict=strict)

    @staticmethod
    def _check_inputs(features, raw, require_raw):
        if features.ndim != 3 or features.shape[1:] != (768, 50):
            raise ValueError("features must have shape [B, 768, 50]")
        if require_raw and raw is None:
            raise ValueError("detail mode requires normalized raw IMU")
        if raw is not None:
            if raw.shape != (features.shape[0], 6, 400):
                raise ValueError("raw must have shape [B, 6, 400]")
            if raw.device != features.device or raw.dtype != features.dtype:
                raise ValueError("raw and features must share device and dtype")

    def forward(self, features, raw=None):
        self._check_inputs(features, raw, self.mode == "detail")
        logits = self.base(features)
        if self.mode == "detail":
            # Keep the original branch's global dropout stream identical across
            # paired candidates.  Extra raw dropout must not consume that stream.
            devices = [raw.device.index if raw.device.index is not None
                       else torch.cuda.current_device()] if raw.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                residual = self.raw_head(self.raw_features(raw))
            logits = logits + residual
        return logits

    def embeddings(self, features, raw=None):
        """Return [B, 400, D]; D=256 (base) or 288 (detail).

        Values are the original interpolated TCN activations, concatenated with
        raw-branch activations in detail mode.  The caller controls eval/no_grad.
        """
        self._check_inputs(features, raw, self.mode == "detail")
        h = self.base.blocks(self.base.proj(
            self.base.norm(features.transpose(1, 2)).transpose(1, 2)))
        h = h @ self.base.upsample_matrix
        if self.mode == "detail":
            h = torch.cat((h, self.raw_features(raw)), dim=1)
        return h.transpose(1, 2)


class DetailTCN(PhaseModel):
    def __init__(self, base: nn.Module):
        super().__init__(base, mode="detail")


def make_model(mode: str, base_factory: Callable[[], nn.Module],
               base_state_dict: Optional[dict] = None):
    """Construct original head FIRST, preserving its initialization order."""
    if mode not in ("base", "detail"):
        raise ValueError("mode must be 'base' or 'detail'")
    base = base_factory()
    if base_state_dict is not None:
        base.load_state_dict(base_state_dict, strict=True)
    return DetailTCN(base) if mode == "detail" else PhaseModel(base)


def predict_logits(model, features, raw=None):
    """Return [B, 4, 400]; caller controls model mode and gradient context."""
    return model(features, raw)


def extract_embeddings(model, features, raw=None):
    return model.embeddings(features, raw)


def make_teacher(student):
    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


@torch.no_grad()
def update_teacher(teacher, student, update: int, decay: float = .99):
    """Call after optimizer.step; update is ZERO-BASED optimizer update index.

    At update=0, copy the first optimized student exactly.  Thereafter use
    min(decay, 1-1/(update+1)).  All buffers (including nonpersistent interpolation
    matrices) are copied, rather than averaged.  EMA is an engineering candidate.
    """
    if update < 0 or int(update) != update or not 0. <= decay < 1.:
        raise ValueError("invalid EMA update index or decay")
    teacher_parameters = dict(teacher.named_parameters())
    student_parameters = dict(student.named_parameters())
    teacher_buffers = dict(teacher.named_buffers())
    student_buffers = dict(student.named_buffers())
    if (teacher_parameters.keys() != student_parameters.keys()
            or teacher_buffers.keys() != student_buffers.keys()):
        raise ValueError("EMA teacher and student architectures differ")
    alpha = min(decay, 1. - 1. / (update + 1.))
    for name, target in teacher_parameters.items():
        value = student_parameters[name].detach()
        if target.shape != value.shape:
            raise ValueError("EMA parameter shape mismatch: " + name)
        target.mul_(alpha).add_(value, alpha=1. - alpha)
    for name, target in teacher_buffers.items():
        target.copy_(student_buffers[name].detach())
    teacher.requires_grad_(False)
    teacher.eval()
    return alpha


def masked_soft_kl(student_logits, teacher_probabilities, threshold: float = .9):
    """Return (loss, mask), retaining full [B,T] denominator.

    student_logits: [B,4,T]; teacher_probabilities: [B,T,4].  Teacher probabilities
    are detached.  KL uses the complete soft distribution and no focal term.
    A fully empty mask produces finite zero loss and zero student gradients.
    """
    if student_logits.ndim != 3 or student_logits.shape[1] != 4:
        raise ValueError("student_logits must have shape [B,4,T]")
    if teacher_probabilities.shape != student_logits.transpose(1, 2).shape:
        raise ValueError("teacher_probabilities must have shape [B,T,4]")
    if not 0. <= threshold <= 1.:
        raise ValueError("threshold must lie in [0,1]")
    q = teacher_probabilities.detach()
    mask = q.max(-1).values >= threshold
    logp = F.log_softmax(student_logits.transpose(1, 2), dim=-1)
    # q.clamp_min is only for log(0); the multiplier remains the original q.
    per_point = (q * (q.clamp_min(torch.finfo(q.dtype).tiny).log() - logp)).sum(-1)
    return (per_point * mask.to(per_point.dtype)).mean(), mask


def scaling(x, generator, sigma: float = .1):
    factors = generator.normal(1., sigma, (len(x), x.shape[1], 1)).astype(np.float32)
    return (x * factors).astype(np.float32)


def strong_view(x, generator, magnitude_sigma: float = .05,
                scaling_sigma: float = .1):
    """Amplitude-only candidate, no time warp; target time coordinates unchanged.

    x is already normalized [B,6,400].  Six smooth amplitude knots are sampled
    independently for each channel.  Output is float32 and is not renormalized.
    """
    if x.ndim != 3 or x.shape[1:] != (6, 400):
        raise ValueError("x must have shape [B,6,400]")
    knots = np.linspace(0, x.shape[-1] - 1, 6)
    factors = generator.normal(1., magnitude_sigma, (len(x), x.shape[1], 6))
    magnitude = CubicSpline(knots, factors, axis=-1)(np.arange(x.shape[-1]))
    return scaling(x * magnitude.astype(np.float32), generator, scaling_sigma)


def gpu_preflight(base_factory: Callable[[], nn.Module], device="cuda:0"):
    """Exercise candidate invariants on an already authorized GPU; no training.

    Caller must perform the project's GPU-load/environment checks and enable
    deterministic algorithms before calling.  No files are written.  Checkpoint
    serialization/reload uses an in-memory buffer; returned facts can be logged.
    """
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("gpu_preflight requires an available CUDA device")
    if not torch.are_deterministic_algorithms_enabled():
        raise AssertionError("enable deterministic algorithms before preflight")
    index = device.index if device.index is not None else torch.cuda.current_device()

    def seed(value):
        torch.random.default_generator.manual_seed(value)
        torch.cuda.default_generators[index].manual_seed(value)

    def equal_states(left, right):
        a, b = left.state_dict(), right.state_dict()
        return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

    with torch.random.fork_rng(devices=[index]):
        seed(1742)
        base = make_model("base", base_factory).to(device).eval()
        seed(1742)
        detail = make_model("detail", base_factory).to(device).eval()
        assert equal_states(base.base, detail.base)
        features = torch.randn(2, 768, 50, device=device)
        raw = torch.randn(2, 6, 400, device=device)
        with torch.no_grad():
            original = base(features, raw)
            assert torch.equal(original, detail(features, raw))
            assert base.embeddings(features, raw).shape == (2, 400, 256)
            assert detail.embeddings(features, raw).shape == (2, 400, 288)
        base.train()
        detail.train()
        seed(1842)
        base_train_logits = base(features, raw)
        base_after_rng = torch.cuda.get_rng_state(index).clone()
        seed(1842)
        detail_train_logits = detail(features, raw)
        assert torch.equal(base_train_logits, detail_train_logits)
        assert torch.equal(base_after_rng, torch.cuda.get_rng_state(index))
        base.eval()
        detail.eval()

        teacher = make_teacher(detail)
        with torch.no_grad():
            for p in detail.parameters():
                p.add_(.125)
        assert update_teacher(teacher, detail, 0) == 0.
        assert equal_states(teacher, detail)
        previous = {k: v.clone() for k, v in teacher.named_parameters()}
        with torch.no_grad():
            for p in detail.parameters():
                p.add_(.25)
        assert update_teacher(teacher, detail, 1) == .5
        for name, value in teacher.named_parameters():
            expected = previous[name] * .5 + dict(detail.named_parameters())[name] * .5
            assert torch.equal(value, expected)
            assert not value.requires_grad
        assert all(torch.equal(v, dict(detail.named_buffers())[k])
                   for k, v in teacher.named_buffers())

        logits = torch.zeros(1, 4, 2, device=device, requires_grad=True)
        q = torch.tensor([[[.94, .02, .02, .02], [.25, .25, .25, .25]]],
                         device=device, requires_grad=True)
        loss, mask = masked_soft_kl(logits, q)
        expected = (q.detach()[0, 0] * (q.detach()[0, 0].log()
                                      + np.log(4.))).sum() / 2.
        assert mask.tolist() == [[True, False]]
        assert torch.allclose(loss, expected)
        loss.backward()
        assert q.grad is None and torch.equal(logits.grad[:, :, 1], torch.zeros_like(logits.grad[:, :, 1]))
        empty_logits = torch.randn(1, 4, 2, device=device, requires_grad=True)
        empty_loss, empty_mask = masked_soft_kl(empty_logits, torch.full((1, 2, 4), .25, device=device))
        empty_loss.backward()
        assert not empty_mask.any() and float(empty_loss) == 0.
        assert torch.equal(empty_logits.grad, torch.zeros_like(empty_logits.grad))

        seed(1942)
        repeat_model = make_model("detail", base_factory).to(device).train()
        gradients = []
        for _ in range(2):
            repeat_model.zero_grad(set_to_none=True)
            seed(2042)
            prediction = repeat_model(features, raw)
            prediction.square().mean().backward()
            gradients.append([p.grad.detach().clone() for p in repeat_model.parameters()])
        assert all(torch.equal(a, b) for a, b in zip(*gradients))
        repeat_model.eval()
        with torch.no_grad():
            before = repeat_model(features, raw)
        buffer = io.BytesIO()
        torch.save({"model_state_dict": repeat_model.state_dict()}, buffer)
        buffer.seek(0)
        restored = make_model("detail", base_factory).to(device).eval()
        restored.load_state_dict(torch.load(buffer, map_location=device, weights_only=False)["model_state_dict"])
        with torch.no_grad():
            assert torch.equal(before, restored(features, raw))

        ones = np.ones((2, 6, 400), dtype=np.float32)
        augmented_a = strong_view(ones, np.random.default_rng(42))
        augmented_b = strong_view(ones, np.random.default_rng(42))
        assert np.array_equal(augmented_a, augmented_b) and np.isfinite(augmented_a).all()
        assert augmented_a.dtype == np.float32 and augmented_a.shape == ones.shape
        return {
            "status": "passed", "device": str(device),
            "base_parameters": sum(p.numel() for p in base.parameters()),
            "detail_parameters": sum(p.numel() for p in detail.parameters()),
            "base_initialization_exact": True, "zero_raw_branch_logits_exact": True,
            "raw_dropout_preserves_base_global_rng": True,
            "ema_startup_and_update_math_exact": True, "ema_buffers_copied": True,
            "teacher_detached": True, "kl_mask_and_total_denominator": True,
            "empty_mask_zero_loss_and_gradients": True, "deterministic_gradients_exact": True,
            "checkpoint_reload_logits_exact": True, "amplitude_augmentation_repeatable": True,
            "embeddings_shapes_verified": True,
        }
