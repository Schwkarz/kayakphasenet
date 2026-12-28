#!/usr/bin/env python3
"""Run one formal outer LOSO fold for E0 with six inner validation folds."""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--e0-script", type=Path, required=True)
    p.add_argument("--test-athlete", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-rate", type=int, default=100)
    p.add_argument("--window-seconds", type=float, default=4.0)
    p.add_argument("--train-stride-seconds", type=float, default=2.0)
    p.add_argument("--eval-stride-seconds", type=float, default=4.0)
    p.add_argument("--min-valid-fraction", type=float, default=0.95)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("e0_base", path.resolve())
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: Any, e0: Any) -> None:
    path.write_text(
        json.dumps(e0.json_ready(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def loader(e0: Any, records: list[Any], mean: np.ndarray, std: np.ndarray, batch: int,
           shuffle: bool, augment: bool, workers: int, device: torch.device,
           seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        e0.WindowDataset(records, mean, std, augment=augment),
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def metric_means(metrics: dict[str, Any]) -> tuple[float, float, float]:
    classes = list(metrics["per_class"].values())
    return (
        float(np.mean([x["precision"] for x in classes])),
        float(np.mean([x["recall"] for x in classes])),
        float(np.mean([x["f1"] for x in classes])),
    )


def train_inner(
    e0: Any,
    train_specs: list[Any],
    val_specs: list[Any],
    args: argparse.Namespace,
    device: torch.device,
    window_samples: int,
    train_stride: int,
    eval_stride: int,
    inner_name: str,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    e0.set_seed(args.seed)
    train_records = e0.build_windows(
        train_specs, window_samples, train_stride, args.min_valid_fraction
    )
    val_records = e0.build_windows(
        val_specs, window_samples, eval_stride, args.min_valid_fraction
    )
    mean, std = e0.channel_statistics(train_specs)
    counts, weights = e0.class_weights(train_records)
    train_loader = loader(
        e0, train_records, mean, std, args.batch_size, True, True,
        args.num_workers, device, args.seed,
    )
    val_loader = loader(
        e0, val_records, mean, std, args.batch_size, False, False,
        args.num_workers, device, args.seed,
    )
    model = e0.RawImuTCN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        ignore_index=e0.IGNORE_INDEX,
    )
    criterion_sum = nn.CrossEntropyLoss(ignore_index=e0.IGNORE_INDEX, reduction="sum")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best: dict[str, Any] | None = None
    best_score = -1.0
    stale = 0
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        batches = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item())
            batches += 1
            global_step += 1
        scheduler.step()
        val_metrics, _, _, _, val_loss = e0.evaluate(
            model, val_loader, device, criterion_sum
        )
        precision, recall, f1 = metric_means(val_metrics)
        row = {
            "stage": "inner_validation",
            "inner_val_athlete": inner_name,
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": loss_sum / max(batches, 1),
            "val_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "accuracy": val_metrics["accuracy"],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "macro_f1": val_metrics["macro_f1"],
            "weighted_f1": val_metrics["weighted_f1"],
        }
        history.append(row)
        print(json.dumps(e0.json_ready(row), ensure_ascii=False), flush=True)
        if row["macro_f1"] > best_score + 1e-6:
            best_score = float(row["macro_f1"])
            stale = 0
            best = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
                "scheduler_state_dict": copy.deepcopy(scheduler.state_dict()),
                "epoch": epoch,
                "global_step": global_step,
                "metric": {"name": "val_macro_f1", "value": best_score},
                "seed": args.seed,
                "inner_val_athlete": inner_name,
                "channel_mean": mean,
                "channel_std": std,
                "class_counts": counts,
                "class_weights": weights,
                "model_name": "RawImuTCN",
            }
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best is None:
        raise RuntimeError(f"inner fold {inner_name} produced no checkpoint")
    return {
        "best": best,
        "best_epoch": int(best["epoch"]),
        "best_val_macro_f1": best_score,
        "train_window_count": len(train_records),
        "val_window_count": len(val_records),
    }


def detailed_test(
    e0: Any,
    model: nn.Module,
    records: list[Any],
    mean: np.ndarray,
    std: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    checkpoint: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], float]:
    test_loader = loader(
        e0, records, mean, std, args.batch_size, False, False,
        args.num_workers, device, args.seed,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=e0.IGNORE_INDEX, reduction="sum")
    truths: list[int] = []
    preds: list[int] = []
    probs_all: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    loss_sum = 0.0
    valid_count = 0
    model.eval()
    with torch.inference_mode():
        for x, y, indices in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            pred = probs.argmax(dim=1)
            loss_sum += float(criterion(logits, y).item())
            for batch_pos, record_index in enumerate(indices.tolist()):
                record = records[record_index]
                y_row = y[batch_pos].cpu().numpy()
                p_row = pred[batch_pos].cpu().numpy()
                prob_row = probs[batch_pos].permute(1, 0).cpu().numpy()
                for offset in np.flatnonzero(y_row != e0.IGNORE_INDEX):
                    truth = int(y_row[offset])
                    prediction = int(p_row[offset])
                    probability = prob_row[offset]
                    sample_id = f"{record.session_id}:{record.start_sample + int(offset)}"
                    truths.append(truth)
                    preds.append(prediction)
                    probs_all.append(probability)
                    rows.append({
                        "sample_id": sample_id,
                        "subject_id": record.athlete_id,
                        "session_id": record.session_id,
                        "window_start": record.start_sample,
                        "sample_offset": int(offset),
                        "absolute_sample_index": record.start_sample + int(offset),
                        "ground_truth": truth,
                        "prediction": prediction,
                        "confidence": float(probability[prediction]),
                        **{f"probability_{e0.PHASE_NAMES[i]}": float(probability[i]) for i in range(4)},
                        "split": "test",
                        "checkpoint": checkpoint,
                        "run_id": args.run_id,
                    })
                    valid_count += 1
    y_true = np.asarray(truths, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)
    probabilities = np.asarray(probs_all, dtype=np.float32)
    return (
        e0.classification_metrics(y_true, y_pred),
        y_true,
        y_pred,
        probabilities,
        rows,
        loss_sum / max(valid_count, 1),
    )


def write_tables(output: Path, history: list[dict[str, Any]], test_rows: list[dict[str, Any]],
                 metrics: dict[str, Any], e0: Any) -> None:
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (output / "predictions/test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(test_rows[0]))
        writer.writeheader()
        writer.writerows(test_rows)
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    np.savetxt(output / "figures/data/confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    with (output / "figures/data/per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for name in e0.PHASE_NAMES:
            writer.writerow({"class": name, **metrics["per_class"][name]})
    with (output / "figures/data/training_curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def plot_outputs(output: Path, history: list[dict[str, Any]], matrix: np.ndarray,
                 phase_names: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for athlete in sorted({str(row["inner_val_athlete"]) for row in history if row["stage"] == "inner_validation"}):
        rows = [row for row in history if row["inner_val_athlete"] == athlete]
        ax.plot([r["epoch"] for r in rows], [r["macro_f1"] for r in rows], label=athlete, linewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(title="Inner validation athlete", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "figures/training_curve.png", dpi=180)
    fig.savefig(output / "figures/training_curve.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    image = ax.imshow(matrix, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(4), phase_names, rotation=30, ha="right")
    ax.set_yticks(range(4), phase_names)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground truth")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(output / "figures/confusion_matrix.png", dpi=180)
    fig.savefig(output / "figures/confusion_matrix.pdf")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    started = time.time()
    output = args.output_dir.resolve()
    for directory in ("checkpoints", "figures/data", "predictions", "artifacts"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError(f"refusing to overwrite completed run: {output}")
    e0 = load_module(args.e0_script)
    e0.set_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats()

    version, sessions = e0.load_manifest(args.manifest, allow_unready=False)
    test_specs = [x for x in sessions if x.athlete_id == args.test_athlete]
    outer_specs = [x for x in sessions if x.athlete_id != args.test_athlete]
    if len(test_specs) != 1 or len({x.athlete_id for x in outer_specs}) != 6:
        raise ValueError("formal outer fold requires one test session and six remaining athletes")
    window_samples = round(args.window_seconds * args.sample_rate)
    train_stride = round(args.train_stride_seconds * args.sample_rate)
    eval_stride = round(args.eval_stride_seconds * args.sample_rate)
    history: list[dict[str, Any]] = []
    inner_results: list[dict[str, Any]] = []
    best_inner_path: Path | None = None
    best_inner_score = -1.0
    for val_athlete in sorted({x.athlete_id for x in outer_specs}):
        val_specs = [x for x in outer_specs if x.athlete_id == val_athlete]
        train_specs = [x for x in outer_specs if x.athlete_id != val_athlete]
        result = train_inner(
            e0, train_specs, val_specs, args, device, window_samples,
            train_stride, eval_stride, val_athlete, history,
        )
        checkpoint_path = output / "checkpoints" / f"inner_val_{val_athlete}_best.pt"
        result["best"]["config"] = vars(args)
        torch.save(result["best"], checkpoint_path)
        inner_results.append({key: value for key, value in result.items() if key != "best"} | {
            "val_athlete": val_athlete,
            "checkpoint": str(checkpoint_path),
        })
        if result["best_val_macro_f1"] > best_inner_score:
            best_inner_score = result["best_val_macro_f1"]
            best_inner_path = checkpoint_path
        del result
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if best_inner_path is None:
        raise RuntimeError("no inner checkpoint")
    shutil.copy2(best_inner_path, output / "checkpoints/best_val.pt")
    best_epochs = [row["best_epoch"] for row in inner_results]
    final_epochs = max(1, int(math.floor(float(np.median(best_epochs)) + 0.5)))

    e0.set_seed(args.seed)
    final_records = e0.build_windows(
        outer_specs, window_samples, train_stride, args.min_valid_fraction
    )
    test_records = e0.build_windows(
        test_specs, window_samples, eval_stride, args.min_valid_fraction
    )
    mean, std = e0.channel_statistics(outer_specs)
    counts, weights = e0.class_weights(final_records)
    final_loader = loader(
        e0, final_records, mean, std, args.batch_size, True, True,
        args.num_workers, device, args.seed,
    )
    model = e0.RawImuTCN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        ignore_index=e0.IGNORE_INDEX,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=final_epochs)
    global_step = 0
    for epoch in range(1, final_epochs + 1):
        model.train()
        loss_sum = 0.0
        batches = 0
        for x, y, _ in final_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item())
            batches += 1
            global_step += 1
        scheduler.step()
        row = {
            "stage": "final_refit",
            "inner_val_athlete": "",
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": loss_sum / max(batches, 1),
            "val_loss": "",
            "learning_rate": optimizer.param_groups[0]["lr"],
            "accuracy": "",
            "precision": "",
            "recall": "",
            "f1": "",
            "macro_f1": "",
            "weighted_f1": "",
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    official_checkpoint = output / "checkpoints/last.pt"
    checkpoint_payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": final_epochs,
        "global_step": global_step,
        "metric": {"name": "inner_median_best_epoch", "value": final_epochs},
        "config": vars(args),
        "random_seed": args.seed,
        "channel_mean": mean,
        "channel_std": std,
        "class_counts": counts,
        "class_weights": weights,
        "model_name": "RawImuTCN",
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    torch.save(checkpoint_payload, official_checkpoint)
    test_metrics, y_true, y_pred, probabilities, test_rows, test_loss = detailed_test(
        e0, model, test_records, mean, std, args, device, str(official_checkpoint)
    )
    train_labels = np.concatenate([r.y[r.y != e0.IGNORE_INDEX] for r in final_records])
    majority_class = int(np.bincount(train_labels, minlength=4).argmax())
    majority_metrics = e0.classification_metrics(
        y_true, np.full_like(y_true, majority_class)
    )
    elapsed = time.time() - started
    peak_mb = (
        torch.cuda.max_memory_allocated(device.index if device.index is not None else 0) / (1024 ** 2)
        if device.type == "cuda" else 0.0
    )
    split_manifest = {
        "dataset_version": version,
        "protocol": "outer_7fold_loso_with_6_inner_leave_one_athlete_validation",
        "test": [e0.asdict(x) for x in test_specs],
        "outer_train": [e0.asdict(x) for x in outer_specs],
        "inner_validation_athletes": [row["val_athlete"] for row in inner_results],
        "train_window_count_final": len(final_records),
        "test_window_count": len(test_records),
    }
    write_json(output / "artifacts/split_manifest.json", split_manifest, e0)
    np.savez_compressed(
        output / "artifacts/train_statistics.npz",
        channel_mean=mean, channel_std=std, class_counts=counts, class_weights=weights,
    )
    np.savez_compressed(
        output / "predictions/test_predictions.npz",
        y_true=y_true, y_pred=y_pred, probabilities=probabilities,
    )
    metrics_payload = {
        "status": "completed",
        "run_id": args.run_id,
        "experiment": "E0 Raw-IMU TCN",
        "dataset_version": version,
        "test_athlete": args.test_athlete,
        "seed": args.seed,
        "inner_folds": inner_results,
        "selected_final_epochs": final_epochs,
        "best_val_metric": float(np.mean([x["best_val_macro_f1"] for x in inner_results])),
        "test_loss": test_loss,
        "test_metric": test_metrics["macro_f1"],
        "models": {"majority": majority_metrics, "raw_imu_tcn": test_metrics},
        "official_checkpoint": str(official_checkpoint),
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_mb": peak_mb,
    }
    write_json(output / "metrics.json", metrics_payload, e0)
    write_json(output / "artifacts/efficiency.json", {
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_mb": peak_mb,
        "device": str(device),
    }, e0)
    write_tables(output, history, test_rows, test_metrics, e0)
    plot_outputs(output, history, np.asarray(test_metrics["confusion_matrix"]), e0.PHASE_NAMES)
    summary = f"""# {args.run_id}\n\n- 状态：completed\n- 论文类别：baseline comparison\n- 目的：建立不依赖预训练的 Raw-IMU TCN 下限。\n- 数据：{version}；外层测试运动员 `{args.test_athlete}`。\n- 划分：外层 LOSO；其余 6 人逐人作为内层验证，共 6 个内层折；测试标签仅在最终模型确定后评估一次。\n- 模型：RawImuTCN；seed={args.seed}。\n- 超参数：lr={args.learning_rate}，weight_decay={args.weight_decay}，batch={args.batch_size}，max_epochs={args.epochs}，patience={args.patience}。\n- 内层最佳 epoch：{best_epochs}；中位数规则得到最终训练 {final_epochs} epoch。\n- 平均内层最佳 Macro-F1：{metrics_payload['best_val_metric']:.6f}。\n- 最终测试 Macro-F1：{test_metrics['macro_f1']:.6f}；Accuracy：{test_metrics['accuracy']:.6f}。\n- 多数类测试 Macro-F1：{majority_metrics['macro_f1']:.6f}。\n- 正式 checkpoint：`{official_checkpoint}`。\n- 异常：无。若测试人为庚或乙，需保留 low phase-support 科学限制。\n- 结论：该折可用于 E0 汇总；需完成 7 折后才判断论文总体结论。\n- 下一步：在完全相同外层折上运行 E1，并聚合逐运动员配对差。\n"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    print(json.dumps({"status": "completed", "run_id": args.run_id,
                      "test_macro_f1": test_metrics["macro_f1"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
