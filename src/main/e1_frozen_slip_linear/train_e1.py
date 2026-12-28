#!/usr/bin/env python3
"""E1：冻结 SLIP Sensor Encoder 的四相位线性探针。

脚本一次运行一个按运动员隔离的 train/val/test fold。SLIP 仅用于推理提取
token，不参与反向传播。线性头的标准化器和 C 值只使用训练/验证运动员，
测试运动员只在最终配置确定后评估一次。
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from torch import nn


IGNORE_INDEX = -100
# 四个动作阶段在数据文件中的原始标签是 1~4；模型内部统一改成 0~3。
PHASE_NAMES = ["entry_catch", "pull_drive", "exit_release", "recovery"]


@dataclass(frozen=True)
class SessionSpec:
    athlete_id: str
    session_id: str
    aligned_npz: str
    annotation_status: str
    annotation_revision: str
    sync_status: str
    sync_version: str
    aligned_npz_sha256: str


@dataclass
class WindowRecord:
    x: np.ndarray
    y: np.ndarray
    athlete_id: str
    session_id: str
    start_sample: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--test-athlete", required=True)
    parser.add_argument("--val-athlete", required=True)
    parser.add_argument("--slip-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate", type=int, default=100)
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument("--train-stride-seconds", type=float, default=2.0)
    parser.add_argument("--eval-stride-seconds", type=float, default=4.0)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--encoder-batch-size", type=int, default=4)
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=[0.001, 0.01, 0.1, 1.0, 10.0],
    )
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--allow-unready-data",
        action="store_true",
        help="仅供接口调试；允许未 approved/未事件校准数据。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查 manifest、数据和划分，不加载 SLIP、不训练线性头。",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path, allow_unready: bool) -> tuple[str, list[SessionSpec]]:
    """读取并验证数据清单，确保实验使用的是可追溯的输入数据。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = str(payload.get("dataset_version", ""))
    raw_sessions = payload.get("sessions")
    if not version:
        raise ValueError("manifest 缺少 dataset_version")
    if not isinstance(raw_sessions, list) or not raw_sessions:
        raise ValueError("manifest.sessions 必须是非空数组")
    required = set(SessionSpec.__dataclass_fields__)
    sessions: list[SessionSpec] = []
    for index, row in enumerate(raw_sessions):
        missing = required - set(row)
        if missing:
            raise ValueError(f"sessions[{index}] 缺少字段: {sorted(missing)}")
        spec = SessionSpec(**{key: str(row[key]) for key in required})
        data_path = Path(spec.aligned_npz)
        if not data_path.is_absolute() or not data_path.is_file():
            raise FileNotFoundError(f"aligned_npz 必须是存在的绝对路径: {data_path}")
        # 正式实验要求标注、同步和文件哈希均已冻结；调试模式才跳过这些门禁。
        if not allow_unready:
            if spec.annotation_status != "approved":
                raise ValueError(f"{spec.session_id}: annotation_status 不是 approved")
            if spec.sync_status != "event_calibrated":
                raise ValueError(f"{spec.session_id}: sync_status 不是 event_calibrated")
            if not spec.aligned_npz_sha256 or spec.aligned_npz_sha256 == "replace_me":
                raise ValueError(f"{spec.session_id}: aligned_npz_sha256 未冻结")
            if file_sha256(data_path) != spec.aligned_npz_sha256:
                raise ValueError(f"{spec.session_id}: NPZ SHA-256 与 manifest 不一致")
        sessions.append(spec)
    return version, sessions


def split_sessions(
    sessions: list[SessionSpec], test_athlete: str, val_athlete: str
) -> dict[str, list[SessionSpec]]:
    """按运动员划分数据，避免同一运动员同时出现在训练和评估集合。"""
    if test_athlete == val_athlete:
        raise ValueError("test-athlete 与 val-athlete 不能相同")
    athletes = {x.athlete_id for x in sessions}
    missing = {test_athlete, val_athlete} - athletes
    if missing:
        raise ValueError(f"manifest 中不存在运动员: {sorted(missing)}")
    result = {"train": [], "val": [], "test": []}
    for item in sessions:
        role = (
            "test"
            if item.athlete_id == test_athlete
            else "val"
            if item.athlete_id == val_athlete
            else "train"
        )
        result[role].append(item)
    if not result["train"]:
        raise ValueError("训练运动员为空；至少需要三名运动员")
    return result


def load_aligned_session(spec: SessionSpec) -> tuple[np.ndarray, np.ndarray]:
    """读取一个对齐后的会话，并将无效监督转换为 IGNORE_INDEX。"""
    with np.load(spec.aligned_npz, allow_pickle=False) as data:
        required = {"imu", "phase_id", "valid_supervision"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{spec.session_id}: NPZ 缺少 {sorted(missing)}")
        imu = np.asarray(data["imu"], dtype=np.float32)
        phase_id = np.asarray(data["phase_id"], dtype=np.int64)
        valid = np.asarray(data["valid_supervision"], dtype=bool)
    if imu.ndim != 2 or imu.shape[1] != 6:
        raise ValueError(f"{spec.session_id}: imu 应为 [N,6]，实际 {imu.shape}")
    if len(imu) != len(phase_id) or len(imu) != len(valid):
        raise ValueError(f"{spec.session_id}: 数组长度不一致")
    if not np.isfinite(imu).all():
        raise ValueError(f"{spec.session_id}: IMU 含 NaN/Inf")
    # 只有 valid_supervision 且标签属于四个阶段的采样点才参与训练。
    target = np.full(len(phase_id), IGNORE_INDEX, dtype=np.int64)
    mask = valid & (phase_id >= 1) & (phase_id <= 4)
    target[mask] = phase_id[mask] - 1
    return imu, target


def build_windows(
    specs: Iterable[SessionSpec],
    window_samples: int,
    stride_samples: int,
    min_valid_fraction: float,
) -> list[WindowRecord]:
    """把连续 IMU 序列切成窗口，并丢弃有效标注比例过低的窗口。"""
    records: list[WindowRecord] = []
    for spec in specs:
        imu, target = load_aligned_session(spec)
        for start in range(0, len(imu) - window_samples + 1, stride_samples):
            stop = start + window_samples
            y = target[start:stop]
            if float(np.mean(y != IGNORE_INDEX)) < min_valid_fraction:
                continue
            # 转置为 [channel, time]，这是 SLIP 的输入布局；标签仍保留 [time]。
            records.append(
                WindowRecord(
                    x=imu[start:stop].T.copy(),
                    y=y.copy(),
                    athlete_id=spec.athlete_id,
                    session_id=spec.session_id,
                    start_sample=start,
                )
            )
    return records


def patch_labels(sample_labels: np.ndarray, patch_size: int) -> np.ndarray:
    """每个 patch 至少半数点有效，再以有效点多数类作为 patch 标签。"""

    if sample_labels.shape[1] % patch_size:
        raise ValueError("窗口长度必须能被 patch-size 整除")
    # SLIP 每个 patch 只产生一个 token，因此先把采样点标签聚合到 patch 粒度。
    patches = sample_labels.reshape(len(sample_labels), -1, patch_size)
    result = np.full(patches.shape[:2], IGNORE_INDEX, dtype=np.int64)
    minimum = int(np.ceil(patch_size / 2))
    for batch_index in range(len(patches)):
        for patch_index in range(patches.shape[1]):
            valid = patches[batch_index, patch_index]
            valid = valid[valid != IGNORE_INDEX]
            if len(valid) >= minimum:
                result[batch_index, patch_index] = int(
                    np.bincount(valid, minlength=4).argmax()
                )
    return result


def load_slip_encoder(
    slip_root: Path, checkpoint_path: Path, device: torch.device
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """构建 SLIP sensor encoder，只加载 sensor_encoder 子模块并冻结参数。"""
    if not slip_root.is_dir():
        raise FileNotFoundError(f"SLIP 根目录不存在: {slip_root}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SLIP checkpoint 不存在: {checkpoint_path}")
    sys.path.insert(0, str(slip_root.resolve()))
    from util.dataset import prepare_patches  # noqa: PLC0415

    config_path = slip_root / "config/sensor_encoder/rope_vit_base.yaml"
    encoder = instantiate(OmegaConf.load(config_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # checkpoint 可能是完整训练快照，也可能直接是 state_dict；两种格式都兼容。
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    prefix = "sensor_encoder."
    encoder_state = {
        key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)
    }
    if not encoder_state:
        raise ValueError("checkpoint 中没有 sensor_encoder.* 权重")
    load_result = encoder.load_state_dict(encoder_state, strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "SLIP 权重未严格匹配："
            f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
        )
    del checkpoint, state, encoder_state
    gc.collect()
    encoder.requires_grad_(False)
    encoder.eval().to(device)
    info = {
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "total_parameters": sum(p.numel() for p in encoder.parameters()),
        "trainable_parameters": sum(p.numel() for p in encoder.parameters() if p.requires_grad),
    }
    return encoder, prepare_patches, info


def extract_tokens(
    encoder: nn.Module,
    prepare_patches: Any,
    records: list[WindowRecord],
    patch_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """提取 SLIP token；同一时间 patch 的六个通道 token 求均值。"""

    # 返回值分别是 [window, patch, embedding]、[window, patch]、[window, time]。
    all_features: list[np.ndarray] = []
    sample_labels = np.stack([item.y for item in records])
    labels = patch_labels(sample_labels, patch_size)
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        sensors: list[list[torch.Tensor]] = []
        masks: list[list[torch.Tensor]] = []
        time_indices: list[list[torch.Tensor]] = []
        for record in batch:
            # 与 SLIP EvalDataset 保持一致：逐窗口、逐通道 mean-absolute normalization。
            scale = np.mean(np.abs(record.x), axis=1, keepdims=True) + 1e-6
            normalized = record.x / scale
            sensor, mask, time_index = prepare_patches(
                normalized, patch_size=patch_size, return_patches=True
            )
            sensors.append([sensor[c].to(device) for c in range(6)])
            masks.append([mask[c].to(device) for c in range(6)])
            time_indices.append([time_index[c].to(device) for c in range(6)])
        # SLIP 已冻结，此处关闭 autograd，降低显存和计算开销。
        with torch.inference_mode():
            tokens, token_mask = encoder(sensors, masks, time_indices)
        if tokens.shape[1] % 6:
            raise RuntimeError(f"SLIP token 数不能被六通道整除: {tokens.shape}")
        # encoder 为每个时间 patch 和每个 IMU 通道产生一个 token；
        # 将六个通道的 token 平均，得到一个融合后的时间 patch 表示。
        patch_count = tokens.shape[1] // 6
        features = tokens.reshape(len(batch), 6, patch_count, -1).mean(dim=1)
        valid_token = token_mask.reshape(len(batch), 6, patch_count).all(dim=1)
        features = features.masked_fill(~valid_token.unsqueeze(-1), 0.0)
        all_features.append(features.float().cpu().numpy())
        print(f"SLIP 特征：{min(start + batch_size, len(records))}/{len(records)}")
    return np.concatenate(all_features), labels, sample_labels


def cache_key(
    dataset_version: str,
    role: str,
    specs: list[SessionSpec],
    patch_size: int,
    checkpoint_sha256: str,
    window_samples: int,
    stride_samples: int,
    min_valid_fraction: float,
) -> str:
    """生成特征缓存键，参数或输入文件变化时自动失效旧缓存。"""
    payload = {
        "dataset_version": dataset_version,
        "role": role,
        "sessions": [
            {
                **asdict(x),
                # 调试模式也绑定实际文件内容，防止标签更新后误用旧缓存。
                "actual_npz_sha256": file_sha256(Path(x.aligned_npz)),
            }
            for x in specs
        ],
        "patch_size": patch_size,
        "checkpoint_sha256": checkpoint_sha256,
        "window_samples": window_samples,
        "stride_samples": stride_samples,
        "min_valid_fraction": min_valid_fraction,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def features_for_role(
    role: str,
    records: list[WindowRecord],
    specs: list[SessionSpec],
    dataset_version: str,
    encoder: nn.Module,
    prepare_patches: Any,
    checkpoint_sha256: str,
    args: argparse.Namespace,
    device: torch.device,
    stride_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取指定 split 的缓存特征；缓存不存在时调用冻结 encoder 提取。"""
    window_samples = round(args.window_seconds * args.sample_rate)
    key = cache_key(
        dataset_version,
        role,
        specs,
        args.patch_size,
        checkpoint_sha256,
        window_samples,
        stride_samples,
        args.min_valid_fraction,
    )
    cache_dir = args.cache_dir or (args.output_dir / "feature_cache")
    cache_path = cache_dir / f"{role}_{key}.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as data:
            print(f"复用已校验缓存：{cache_path}")
            return data["features"], data["patch_labels"], data["sample_labels"]

    features, labels, sample_labels = extract_tokens(
        encoder,
        prepare_patches,
        records,
        args.patch_size,
        args.encoder_batch_size,
        device,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        features=features,
        patch_labels=labels,
        sample_labels=sample_labels,
        cache_key=np.asarray(key),
    )
    return features, labels, sample_labels


def flatten_valid(
    features: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """去掉无效 patch，并把窗口维与 patch 维展平为分类器样本维。"""
    mask = labels.reshape(-1) != IGNORE_INDEX
    return features.reshape(-1, features.shape[-1])[mask], labels.reshape(-1)[mask]


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """计算总体、类别均衡和逐类别指标，供论文结果直接复用。"""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(4), zero_division=0
    )
    return {
        "sample_count": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "per_class": {
            PHASE_NAMES[i]: {
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": support[i],
            }
            for i in range(4)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(4)),
    }


def ensure_output_dir(path: Path, dry_run: bool) -> None:
    if dry_run:
        return
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"拒绝覆盖非空结果目录: {path}")
    path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    if not (0.0 < args.min_valid_fraction <= 1.0):
        raise ValueError("min-valid-fraction 必须在 (0,1] 内")
    window_samples = round(args.window_seconds * args.sample_rate)
    if window_samples % args.patch_size:
        raise ValueError("窗口采样点数必须能被 patch-size 整除")

    # 先完成所有数据和划分检查；dry-run 可以在不加载 GPU 模型的情况下验证这些内容。
    dataset_version, sessions = load_manifest(args.manifest, args.allow_unready_data)
    split = split_sessions(sessions, args.test_athlete, args.val_athlete)
    train_stride = round(args.train_stride_seconds * args.sample_rate)
    eval_stride = round(args.eval_stride_seconds * args.sample_rate)
    records = {
        "train": build_windows(
            split["train"], window_samples, train_stride, args.min_valid_fraction
        ),
        "val": build_windows(
            split["val"], window_samples, eval_stride, args.min_valid_fraction
        ),
        "test": build_windows(
            split["test"], window_samples, eval_stride, args.min_valid_fraction
        ),
    }
    for role, rows in records.items():
        if not rows:
            raise ValueError(f"{role} 没有满足有效标签比例的窗口")

    split_summary = {
        "dataset_version": dataset_version,
        "formal_protocol": not args.allow_unready_data,
        "roles": {
            role: {
                "athletes": sorted({x.athlete_id for x in specs}),
                "sessions": [asdict(x) for x in specs],
                "window_count": len(records[role]),
            }
            for role, specs in split.items()
        },
        "window_samples": window_samples,
        "patch_size": args.patch_size,
        "train_stride_samples": train_stride,
        "eval_stride_samples": eval_stride,
        "min_valid_fraction": args.min_valid_fraction,
    }
    print(json.dumps(json_ready(split_summary), ensure_ascii=False, indent=2))
    if args.dry_run:
        print("DRY RUN PASS：未加载 SLIP、未提取特征、未训练线性头。")
        return 0

    ensure_output_dir(args.output_dir, dry_run=False)
    write_json(args.output_dir / "split_manifest.json", split_summary)
    write_json(args.output_dir / "arguments.json", vars(args))

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但 taac 环境检测不到 CUDA")
    device = torch.device(args.device)
    encoder, prepare_patches, encoder_info = load_slip_encoder(
        args.slip_root, args.checkpoint, device
    )
    write_json(args.output_dir / "slip_encoder_info.json", encoder_info)

    # 三个 split 共用同一个冻结 encoder，但训练窗口和评估窗口使用不同 stride。
    role_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for role in ("train", "val", "test"):
        stride = train_stride if role == "train" else eval_stride
        role_data[role] = features_for_role(
            role,
            records[role],
            split[role],
            dataset_version,
            encoder,
            prepare_patches,
            encoder_info["checkpoint_sha256"],
            args,
            device,
            stride,
        )
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    x_train, y_train = flatten_valid(role_data["train"][0], role_data["train"][1])
    x_val, y_val = flatten_valid(role_data["val"][0], role_data["val"][1])
    x_test, y_test = flatten_valid(role_data["test"][0], role_data["test"][1])
    if len(np.unique(y_train)) != 4:
        raise ValueError("训练折没有覆盖全部四个相位")

    # 标准化器只在训练 patch 上 fit，防止验证集/测试集统计量泄漏到训练过程。
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    candidates: list[dict[str, Any]] = []
    best_model: LogisticRegression | None = None
    best_score = -1.0
    best_c = None
    # C 是唯一需要调的线性头超参数；只用验证集 macro-F1 选最优值。
    # 测试集在此之前完全不参与模型选择。
    for c_value in args.c_grid:
        model = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=args.max_iter,
            solver="lbfgs",
            random_state=args.seed,
        )
        model.fit(x_train_scaled, y_train)
        val_pred = model.predict(x_val_scaled)
        score = f1_score(y_val, val_pred, average="macro", zero_division=0)
        row = {"C": c_value, "val_macro_f1": score, "iterations": model.n_iter_}
        candidates.append(row)
        print(json.dumps(json_ready(row), ensure_ascii=False))
        if score > best_score + 1e-9:
            best_model = model
            best_score = float(score)
            best_c = float(c_value)
    if best_model is None:
        raise RuntimeError("线性探针训练失败")

    # 选定 C 后才首次在测试 patch 上预测，得到最终 patch-level 指标。
    x_test_scaled = scaler.transform(x_test)
    patch_pred = best_model.predict(x_test_scaled)
    patch_metrics = classification_metrics(y_test, patch_pred)

    # 还原每个 patch 的预测，再重复到原始采样率；该指标会暴露 patch 边界分辨率损失。
    test_features, test_patch_labels, test_sample_labels = role_data["test"]
    all_patch_pred = best_model.predict(
        scaler.transform(test_features.reshape(-1, test_features.shape[-1]))
    ).reshape(test_features.shape[:2])
    sample_pred = np.repeat(all_patch_pred, args.patch_size, axis=1)
    sample_mask = test_sample_labels != IGNORE_INDEX
    sample_true_valid = test_sample_labels[sample_mask]
    sample_pred_valid = sample_pred[sample_mask]
    sample_metrics = classification_metrics(sample_true_valid, sample_pred_valid)

    with (args.output_dir / "e1_linear_probe.pkl").open("wb") as stream:
        pickle.dump(
            {
                "scaler": scaler,
                "classifier": best_model,
                "best_C": best_c,
                "phase_names": PHASE_NAMES,
                "patch_size": args.patch_size,
                "checkpoint_sha256": encoder_info["checkpoint_sha256"],
            },
            stream,
        )
    write_json(
        args.output_dir / "metrics.json",
        {
            "formal_protocol": not args.allow_unready_data,
            "best_C": best_c,
            "best_val_macro_f1": best_score,
            "candidates": candidates,
            "patch_level": patch_metrics,
            "sample_level_100hz": sample_metrics,
        },
    )
    np.savez_compressed(
        args.output_dir / "test_predictions.npz",
        patch_true=y_test,
        patch_pred=patch_pred,
        patch_pred_by_window=all_patch_pred,
        sample_true=test_sample_labels,
        sample_pred=sample_pred,
    )
    print(f"E1 完成，结果目录：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
