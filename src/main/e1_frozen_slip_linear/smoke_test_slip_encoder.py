#!/usr/bin/env python3
"""用一个已对齐的 4 秒皮划艇窗口验证预训练 SLIP Sensor Encoder。

这不是模型效果实验，也不会训练或改写 checkpoint。脚本只完成：

1. 读取 ``align_video_imu.py`` 生成的 ``slip_windows_4s.npz``；
2. 采用 SLIP ``EvalDataset`` 相同的逐通道 mean-absolute 归一化；
3. 按 16 点 patch 输入冻结的 ``rope_vit_base`` Sensor Encoder；
4. 检查 checkpoint 键、输出形状、有限值和池化向量，并保存一个 embedding。

只有一个运动员的一段标注时，任何准确率都没有论文意义，所以本脚本刻意不拟合
任务头。它的用途是证明“人工视频标签 → 对齐 IMU → SLIP 编码”链路可运行。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


LOCAL_TZ = timezone(timedelta(hours=8))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-npz", type=Path, required=True)
    parser.add_argument("--slip-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.slip_root.resolve()))
    from util.dataset import prepare_patches  # noqa: PLC0415

    dataset = np.load(args.windows_npz)
    x = np.asarray(dataset["X"], dtype=np.float32)
    phase_y = np.asarray(dataset["phase_y"], dtype=np.int8)
    label_mask = np.asarray(dataset["label_mask"], dtype=bool)
    period_s = np.asarray(dataset["period_s"], dtype=np.float32)
    if len(x) == 0:
        raise ValueError("slip_windows_4s.npz 中没有窗口")

    coverage = label_mask.mean(axis=1)
    candidates = np.flatnonzero(np.isclose(coverage, 1.0) & np.isfinite(period_s))
    if len(candidates):
        # 在完全标注窗口中选周期最接近样本中位数的一段，避免专挑极端动作。
        target_period = float(np.nanmedian(period_s[candidates]))
        selected = int(candidates[np.argmin(np.abs(period_s[candidates] - target_period))])
    else:
        selected = int(np.nanargmax(coverage))
    window = x[selected]

    # 与官方 EvalDataset 完全相同：每个通道除以该窗口的 mean(abs(x))+1e-6。
    channel_scale = np.mean(np.abs(window) + 1e-6, axis=1, keepdims=True)
    normalized = window / channel_scale
    sensor, mask, time_index = prepare_patches(
        normalized, patch_size=args.patch_size, return_patches=True
    )

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        requested_device = torch.device("cpu")

    sensor_cfg = OmegaConf.load(
        args.slip_root / "config/sensor_encoder/rope_vit_base.yaml"
    )
    encoder = instantiate(sensor_cfg)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    prefix = "sensor_encoder."
    encoder_state = {
        key[len(prefix) :]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if not encoder_state:
        raise ValueError("checkpoint 中未找到 sensor_encoder.* 权重")
    load_result = encoder.load_state_dict(encoder_state, strict=False)
    encoder.requires_grad_(False)
    encoder.eval().to(requested_device)

    # FlexMLP 输入为 batch → channel → [num_patch, patch_size] 的嵌套列表。
    sensor_batch = [[sensor[channel].to(requested_device) for channel in range(sensor.shape[0])]]
    mask_batch = [[mask[channel].to(requested_device) for channel in range(mask.shape[0])]]
    time_batch = [
        [time_index[channel].to(requested_device) for channel in range(time_index.shape[0])]
    ]
    with torch.inference_mode():
        tokens, token_mask = encoder(sensor_batch, mask_batch, time_batch)
        flat_mask = token_mask.reshape(token_mask.shape[0], -1, 1).bool()
        pooled = tokens.masked_fill(~flat_mask, 0).sum(dim=1) / flat_mask.sum(
            dim=1
        ).clamp(min=1)

    embedding = pooled.detach().float().cpu().numpy()
    np.save(args.output_dir / "first_window_slip_embedding.npy", embedding)
    phase_ids, phase_counts = np.unique(phase_y[selected], return_counts=True)
    summary = {
        "schema_version": "kayak-slip-encoder-smoke-v1",
        "created_at": datetime.now(tz=LOCAL_TZ).isoformat(timespec="seconds"),
        "purpose": (
            "仅验证人工标签→时间戳对齐IMU→冻结SLIP Sensor Encoder；"
            "不是性能评估，不报告准确率。"
        ),
        "source_windows": str(args.windows_npz.resolve()),
        "slip_root": str(args.slip_root.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "selected_window_index": selected,
        "input_shape": list(window.shape),
        "input_dtype": str(window.dtype),
        "window_period_target_s": float(period_s[selected]),
        "manual_label_coverage_pct": 100.0 * float(label_mask[selected].mean()),
        "window_phase_counts": {
            str(int(key)): int(value) for key, value in zip(phase_ids, phase_counts)
        },
        "normalization": "x_c / mean_t(abs(x_c) + 1e-6)",
        "normalized_channel_mean_abs": np.mean(
            np.abs(normalized), axis=1
        ).tolist(),
        "patch_size": int(args.patch_size),
        "patches_per_channel": int(sensor.shape[1]),
        "device": str(requested_device),
        "cuda_device_name": (
            torch.cuda.get_device_name(requested_device)
            if requested_device.type == "cuda"
            else None
        ),
        "checkpoint_load_missing_keys": list(load_result.missing_keys),
        "checkpoint_load_unexpected_keys": list(load_result.unexpected_keys),
        "encoder_total_parameters": int(
            sum(parameter.numel() for parameter in encoder.parameters())
        ),
        "encoder_trainable_parameters": int(
            sum(
                parameter.numel()
                for parameter in encoder.parameters()
                if parameter.requires_grad
            )
        ),
        "token_shape": list(tokens.shape),
        "token_mask_shape": list(token_mask.shape),
        "pooled_embedding_shape": list(embedding.shape),
        "pooled_embedding_finite": bool(np.all(np.isfinite(embedding))),
        "pooled_embedding_l2_norm": float(np.linalg.norm(embedding)),
        "output_embedding": str(
            (args.output_dir / "first_window_slip_embedding.npy").resolve()
        ),
        "status": "PASS" if np.all(np.isfinite(embedding)) else "FAIL",
    }
    with (args.output_dir / "slip_encoder_smoke_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
