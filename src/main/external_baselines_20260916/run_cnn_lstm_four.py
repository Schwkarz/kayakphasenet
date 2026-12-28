#!/usr/bin/env python3
"""Train one outer fold of the frozen four-athlete dense CNN-LSTM baseline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
HERE = Path(__file__).resolve().parent
COMMON_DIR = ROOT / "src/main/common_four_deterministic"
sys.path.insert(0, str(COMMON_DIR))
sys.path.insert(0, str(HERE))

import common_four as common  # noqa: E402
from cnn_lstm_model import DenseCNNLSTM, parameter_count  # noqa: E402

PROTOCOL = ROOT / "configs/external_baselines_20260916/cnn_lstm_protocol.yaml"
TEMPORAL_EVALUATOR = ROOT / "scripts/eval/temporal_segmentation_metrics_20260913.py"
CLASS_NAMES = list(common.NAMES)
NUM_CLASSES = len(CLASS_NAMES)
CANDIDATES = [(64, 3e-4), (64, 1e-3), (64, 3e-3), (128, 3e-4), (128, 1e-3), (128, 3e-3)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=json_default) + "\n",
        encoding="utf-8",
    )


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def run_text(command: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    return (result.stdout + result.stderr).strip()


def set_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def capture_environment(out: Path) -> dict:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "amp_enabled": False,
        "precision": "float32",
    }
    if torch.cuda.is_available():
        info.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "device_capability": torch.cuda.get_device_capability(0),
                "device_total_memory": torch.cuda.get_device_properties(0).total_memory,
            }
        )
    dump_json(out / "environment.json", info)
    (out / "pip_freeze.txt").write_text(run_text([sys.executable, "-m", "pip", "freeze"]) + "\n")
    (out / "nvidia_smi_start.txt").write_text(run_text(["nvidia-smi"]) + "\n")
    git_status = run_text(["git", "status", "--short", "--branch"], ROOT)
    git_commit = run_text(["git", "rev-parse", "HEAD"], ROOT)
    if "fatal:" in git_commit:
        git_commit = "NO_COMMIT"
    (out / "git_status.txt").write_text(git_status + "\n")
    (out / "git_commit.txt").write_text(git_commit + "\n")
    return {**info, "git_commit": git_commit}


def copy_sources(out: Path) -> dict:
    snapshot = out / "artifacts/code_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    sources = [
        Path(__file__).resolve(),
        HERE / "cnn_lstm_model.py",
        PROTOCOL,
        COMMON_DIR / "common_four.py",
        TEMPORAL_EVALUATOR,
    ]
    records = {}
    for source in sources:
        destination = snapshot / source.name
        shutil.copy2(source, destination)
        records[str(source)] = {"sha256": sha256(source), "snapshot": str(destination)}
    dump_json(out / "artifacts/source_hashes.json", records)
    return records


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def fit_normalization(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    channel_sum = np.zeros(6, dtype=np.float64)
    channel_sq = np.zeros(6, dtype=np.float64)
    count = 0
    source_files = []
    for row in rows:
        with np.load(row["aligned_npz"]) as z:
            imu = np.asarray(z["imu"], dtype=np.float64)
        channel_sum += imu.sum(axis=0)
        channel_sq += np.square(imu).sum(axis=0)
        count += len(imu)
        source_files.append({"athlete": row["athlete_id"], "path": row["aligned_npz"], "sha256": row["aligned_npz_sha256"]})
    mean = channel_sum / count
    variance = np.maximum(channel_sq / count - np.square(mean), 1e-12)
    std = np.sqrt(variance)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or not np.all(std > 0):
        raise ValueError("Invalid training-person normalization")
    return mean.astype(np.float32), std.astype(np.float32), {
        "sample_count": int(count), "mean": mean.tolist(), "std": std.tolist(), "source_files": source_files
    }


def concatenate_people(names: list[str], data: dict[str, dict]) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([data[name]["x"] for name in names]), np.concatenate([data[name]["y"] for name in names])


def class_weights(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(y[y >= 0].reshape(-1), minlength=NUM_CLASSES).astype(np.int64)
    if np.any(counts == 0):
        raise ValueError(f"Training split has empty class: {counts.tolist()}")
    weights = counts.sum() / (NUM_CLASSES * counts.astype(np.float64))
    return counts, weights.astype(np.float32)


def pointwise_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Use the deterministic 2-D CUDA CE kernel without changing pointwise loss."""
    flat_logits = logits.transpose(1, 2).reshape(-1, NUM_CLASSES)
    flat_labels = labels.reshape(-1)
    return F.cross_entropy(flat_logits, flat_labels, weight=weights, ignore_index=-100, reduction=reduction)


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    weights: torch.Tensor,
    device: torch.device,
    include_embeddings: bool = False,
) -> tuple[np.ndarray, float, np.ndarray | None]:
    model.eval()
    probabilities = []
    encoded = []
    loss_sum = 0.0
    valid_count = 0
    for start in range(0, len(x), 32):
        xb = torch.from_numpy(normalize(x[start : start + 32], mean, std)).to(device)
        yb = torch.from_numpy(y[start : start + 32]).to(device)
        logits = model(xb)
        valid = yb >= 0
        loss_sum += float(pointwise_cross_entropy(logits, yb, weights, reduction="sum").item())
        valid_count += int(valid.sum().item())
        probabilities.append(torch.softmax(logits, dim=1).transpose(1, 2).cpu().numpy())
        if include_embeddings:
            encoded.append(model.encode(xb).cpu().numpy())
    probs = np.concatenate(probabilities).astype(np.float32)
    embedding = np.concatenate(encoded).astype(np.float32) if include_embeddings else None
    return probs, loss_sum / max(valid_count, 1), embedding


def checkpoint_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    global_step: int,
    seed: int,
    hidden_size: int,
    learning_rate: float,
    mean: np.ndarray,
    std: np.ndarray,
    counts: np.ndarray,
    weights: np.ndarray,
    train_people: list[str],
    validation_person: str | None,
    role: str,
    metric: dict,
) -> dict:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "seed": int(seed),
        "architecture": {"name": "DenseCNNLSTM", "hidden_size": hidden_size, "dropout": 0.5, "classes": NUM_CLASSES},
        "training": {"learning_rate": learning_rate, "weight_decay": 1e-4, "batch_size": 16, "role": role},
        "normalization": {"mean": mean, "std": std},
        "class_counts": counts,
        "class_weights": weights,
        "train_people": train_people,
        "validation_person": validation_person,
        "metric": metric,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    }


def train_inner(
    *,
    candidate_index: int,
    hidden_size: int,
    learning_rate: float,
    train_people: list[str],
    validation_person: str,
    rows_by_name: dict[str, dict],
    train_data: dict[str, dict],
    eval_data: dict[str, dict],
    seed: int,
    device: torch.device,
    checkpoint_path: Path,
    history: list[dict],
) -> dict:
    split_seed = seed * 1000 + candidate_index * 10 + common.INCLUDED.index(validation_person)
    set_determinism(split_seed)
    mean, std, norm_record = fit_normalization([rows_by_name[name] for name in train_people])
    x_train, y_train = concatenate_people(train_people, train_data)
    x_val, y_val = eval_data[validation_person]["x"], eval_data[validation_person]["y"]
    counts, weights_np = class_weights(y_train)
    weights = torch.from_numpy(weights_np).to(device)
    model = DenseCNNLSTM(hidden_size=hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    global_step = 0
    best_metric = -math.inf
    best_epoch = 0
    best_val_loss = math.inf
    epochs_without_improvement = 0
    generator = torch.Generator(device="cpu").manual_seed(split_seed)
    x_normalized = normalize(x_train, mean, std)

    for epoch in range(1, 81):
        model.train()
        permutation = torch.randperm(len(x_normalized), generator=generator).numpy()
        train_loss_sum = 0.0
        train_valid = 0
        for start in range(0, len(permutation), 16):
            indices = permutation[start : start + 16]
            xb = torch.from_numpy(x_normalized[indices]).to(device)
            yb = torch.from_numpy(y_train[indices]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = pointwise_cross_entropy(logits, yb, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite inner training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            valid = int((yb >= 0).sum().item())
            train_loss_sum += float(loss.item()) * valid
            train_valid += valid
            global_step += 1
        scheduler.step()
        probs, val_loss, _ = predict(model, x_val, y_val, mean, std, weights, device)
        prediction = probs.argmax(axis=-1)
        val_metrics = common.metrics(y_val, prediction)
        row = {
            "stage": "inner",
            "candidate_index": candidate_index,
            "hidden_size": hidden_size,
            "learning_rate": learning_rate,
            "inner_validation_person": validation_person,
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss_sum / max(train_valid, 1),
            "val_loss": val_loss,
            "learning_rate_current": optimizer.param_groups[0]["lr"],
            **{f"val_{key}": val_metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1")},
        }
        history.append(row)
        if val_metrics["macro_f1"] > best_metric + 1e-12:
            best_metric = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                checkpoint_payload(
                    model, optimizer, scheduler, epoch, global_step, split_seed, hidden_size, learning_rate,
                    mean, std, counts, weights_np, train_people, validation_person, "inner_candidate_best", val_metrics,
                ),
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= 12:
            break
    if not checkpoint_path.exists():
        raise RuntimeError("Inner checkpoint was not created")
    return {
        "candidate_index": candidate_index,
        "hidden_size": hidden_size,
        "learning_rate": learning_rate,
        "train_people": train_people,
        "validation_person": validation_person,
        "best_epoch": best_epoch,
        "best_macro_f1": best_metric,
        "best_val_loss": best_val_loss,
        "epochs_ran": epoch,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "normalization": norm_record,
        "class_counts": counts.tolist(),
        "class_weights": weights_np.tolist(),
    }


def train_refit(
    *,
    hidden_size: int,
    learning_rate: float,
    epochs: int,
    train_people: list[str],
    rows_by_name: dict[str, dict],
    train_data: dict[str, dict],
    seed: int,
    device: torch.device,
    last_path: Path,
    history: list[dict],
) -> tuple[torch.nn.Module, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    set_determinism(seed)
    mean, std, norm_record = fit_normalization([rows_by_name[name] for name in train_people])
    x_train, y_train = concatenate_people(train_people, train_data)
    counts, weights_np = class_weights(y_train)
    weights = torch.from_numpy(weights_np).to(device)
    model = DenseCNNLSTM(hidden_size=hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x_normalized = normalize(x_train, mean, std)
    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(x_normalized), generator=generator).numpy()
        train_loss_sum = 0.0
        train_valid = 0
        for start in range(0, len(permutation), 16):
            indices = permutation[start : start + 16]
            xb = torch.from_numpy(x_normalized[indices]).to(device)
            yb = torch.from_numpy(y_train[indices]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = pointwise_cross_entropy(logits, yb, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite refit training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            valid = int((yb >= 0).sum().item())
            train_loss_sum += float(loss.item()) * valid
            train_valid += valid
            global_step += 1
        scheduler.step()
        history.append(
            {
                "stage": "outer_refit",
                "candidate_index": -1,
                "hidden_size": hidden_size,
                "learning_rate": learning_rate,
                "inner_validation_person": "",
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": train_loss_sum / max(train_valid, 1),
                "val_loss": "",
                "learning_rate_current": optimizer.param_groups[0]["lr"],
                "val_accuracy": "",
                "val_balanced_accuracy": "",
                "val_macro_f1": "",
                "val_micro_f1": "",
                "val_weighted_f1": "",
            }
        )
    torch.save(
        checkpoint_payload(
            model, optimizer, scheduler, epochs, global_step, seed, hidden_size, learning_rate,
            mean, std, counts, weights_np, train_people, None, "outer_refit_last", {},
        ),
        last_path,
    )
    return model, mean, std, counts, weights_np, norm_record


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-person", required=True, choices=common.INCLUDED)
    parser.add_argument("--seed", required=True, type=int, choices=[42, 43, 44])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for directory in ["checkpoints", "predictions", "figures/data", "artifacts"]:
        (out / directory).mkdir(parents=True, exist_ok=True)
    (out / "command.txt").write_text(" ".join(sys.argv) + "\n")
    started = time.time()
    status = "failed"
    try:
        if args.device != "cuda:0" or not torch.cuda.is_available():
            raise RuntimeError("This frozen protocol requires an available CUDA GPU and --device cuda:0")
        if not PROTOCOL.exists() or "status: frozen_before_results" not in PROTOCOL.read_text():
            raise RuntimeError("Frozen protocol is missing or invalid")
        set_determinism(args.seed)
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        environment = capture_environment(out)
        source_hashes = copy_sources(out)
        shutil.copy2(PROTOCOL, out / "config.yaml")
        manifest = common.manifest()
        rows_by_name = {row["athlete_id"]: row for row in manifest["sessions"]}
        if list(rows_by_name) != common.INCLUDED:
            raise AssertionError("Unexpected cohort ordering")
        train_people = [name for name in common.INCLUDED if name != args.test_person]
        train_data = {name: common.data_for(rows_by_name[name], "train", features=False) for name in common.INCLUDED}
        eval_data = {name: common.data_for(rows_by_name[name], "eval", features=False) for name in common.INCLUDED}
        data_checks = {
            "manifest": str(common.MANIFEST),
            "manifest_sha256": common.sha(common.MANIFEST),
            "included": common.INCLUDED,
            "excluded": common.EXCLUDED,
            "july_used": False,
            "gap_test": common.gap_test(),
            "people": {},
        }
        for name in common.INCLUDED:
            data_checks["people"][name] = {
                "train_windows": len(train_data[name]["x"]),
                "eval_windows": len(eval_data[name]["x"]),
                "train_shape": list(train_data[name]["x"].shape),
                "eval_shape": list(eval_data[name]["x"].shape),
                "train_class_counts": np.bincount(train_data[name]["y"][train_data[name]["y"] >= 0], minlength=4).tolist(),
                "eval_class_counts": np.bincount(eval_data[name]["y"][eval_data[name]["y"] >= 0], minlength=4).tolist(),
                "eval_timestamps_unique": len(np.unique(eval_data[name]["t"])) == eval_data[name]["t"].size,
            }
        dump_json(out / "artifacts/data_checks.json", data_checks)
        history: list[dict] = []
        inner_records = []
        candidate_summaries = []
        for candidate_index, (hidden_size, learning_rate) in enumerate(CANDIDATES):
            candidate_records = []
            for validation_person in train_people:
                inner_train_people = [name for name in train_people if name != validation_person]
                checkpoint_name = f"inner_{validation_person}_h{hidden_size}_lr{learning_rate:.0e}_best.pt"
                record = train_inner(
                    candidate_index=candidate_index,
                    hidden_size=hidden_size,
                    learning_rate=learning_rate,
                    train_people=inner_train_people,
                    validation_person=validation_person,
                    rows_by_name=rows_by_name,
                    train_data=train_data,
                    eval_data=eval_data,
                    seed=args.seed,
                    device=torch.device(args.device),
                    checkpoint_path=out / "checkpoints" / checkpoint_name,
                    history=history,
                )
                inner_records.append(record)
                candidate_records.append(record)
                print(
                    json.dumps(
                        {
                            "event": "inner_complete",
                            "candidate": candidate_index,
                            "hidden_size": hidden_size,
                            "learning_rate": learning_rate,
                            "validation_person": validation_person,
                            "best_epoch": record["best_epoch"],
                            "best_macro_f1": record["best_macro_f1"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            summary = {
                "candidate_index": candidate_index,
                "hidden_size": hidden_size,
                "learning_rate": learning_rate,
                "mean_inner_macro_f1": float(np.mean([r["best_macro_f1"] for r in candidate_records])),
                "inner_best_epochs": [r["best_epoch"] for r in candidate_records],
                "inner_results": candidate_records,
            }
            candidate_summaries.append(summary)
            dump_json(out / "artifacts/inner_search_partial.json", {"candidates": candidate_summaries})
        selected = max(candidate_summaries, key=lambda row: (row["mean_inner_macro_f1"], -row["candidate_index"]))
        selected_epochs = selected["inner_best_epochs"]
        refit_epochs = max(1, int(math.floor(float(np.median(selected_epochs)) + 0.5)))
        selected["refit_epochs"] = refit_epochs
        selection = {
            "selection_metric": "mean pointwise Macro-F1 across three inner validation people",
            "candidate_order": "hidden size ascending, then learning rate ascending; earlier wins exact ties",
            "candidates": candidate_summaries,
            "selected_candidate_index": selected["candidate_index"],
            "selected_hidden_size": selected["hidden_size"],
            "selected_learning_rate": selected["learning_rate"],
            "selected_mean_inner_macro_f1": selected["mean_inner_macro_f1"],
            "selected_inner_best_epochs": selected_epochs,
            "outer_refit_epochs": refit_epochs,
            "outer_test_accessed_during_selection": False,
        }
        dump_json(out / "artifacts/inner_search.json", selection)
        print(json.dumps({"event": "selection_complete", **{k: selection[k] for k in (
            "selected_candidate_index", "selected_hidden_size", "selected_learning_rate",
            "selected_mean_inner_macro_f1", "outer_refit_epochs")}}, ensure_ascii=False), flush=True)
        best_inner = max(selected["inner_results"], key=lambda row: (row["best_macro_f1"], -common.INCLUDED.index(row["validation_person"])))
        shutil.copy2(best_inner["checkpoint"], out / "checkpoints/best_val.pt")

        model, mean, std, counts, weights_np, outer_norm = train_refit(
            hidden_size=selected["hidden_size"],
            learning_rate=selected["learning_rate"],
            epochs=refit_epochs,
            train_people=train_people,
            rows_by_name=rows_by_name,
            train_data=train_data,
            seed=args.seed,
            device=torch.device(args.device),
            last_path=out / "checkpoints/last.pt",
            history=history,
        )
        write_csv(out / "training_curve.csv", history)
        weights = torch.from_numpy(weights_np).to(args.device)
        test = eval_data[args.test_person]
        probs, test_loss, embedding = predict(model, test["x"], test["y"], mean, std, weights, torch.device(args.device), True)
        predictions = probs.argmax(axis=-1).astype(np.int64)
        test_metrics = common.metrics(test["y"], predictions)
        sample_ids = np.stack(
            [np.arange(int(start), int(start) + 400, dtype=np.int64) for start in test["start"]]
        )
        valid = test["y"] >= 0
        np.savez_compressed(
            out / "predictions/test_predictions.npz",
            labels=test["y"],
            predictions=predictions,
            timestamp_ms=test["t"],
            y_true=test["y"],
            y_pred=predictions,
            probabilities=probs,
            timestamps_ms=test["t"],
            window_start=test["start"],
            sample_ids=sample_ids,
            athlete_id=np.array(args.test_person),
        )
        prediction_rows = []
        for window_index in range(len(predictions)):
            for time_index in np.flatnonzero(valid[window_index]):
                prediction_rows.append(
                    {
                        "athlete_id": args.test_person,
                        "window_index": window_index,
                        "time_index": int(time_index),
                        "sample_id": int(sample_ids[window_index, time_index]),
                        "timestamp_ms": float(test["t"][window_index, time_index]),
                        "y_true": int(test["y"][window_index, time_index]),
                        "y_pred": int(predictions[window_index, time_index]),
                        **{f"prob_{name}": float(probs[window_index, time_index, i]) for i, name in enumerate(CLASS_NAMES)},
                    }
                )
        write_csv(out / "predictions/test_predictions.csv", prediction_rows)
        np.savez_compressed(
            out / "artifacts/test_embeddings.npz",
            embeddings=embedding[valid],
            labels=test["y"][valid],
            predictions=predictions[valid],
            sample_ids=sample_ids[valid],
            timestamps_ms=test["t"][valid],
        )
        np.savez_compressed(
            out / "figures/data/confusion_matrix.npz",
            confusion_matrix=np.asarray(test_metrics["confusion_matrix"], dtype=np.int64),
            class_names=np.asarray(CLASS_NAMES),
        )
        dump_json(out / "figures/data/per_class_metrics.json", test_metrics["per_class"])

        reloaded = DenseCNNLSTM(selected["hidden_size"]).to(args.device)
        saved = torch.load(out / "checkpoints/last.pt", map_location=args.device, weights_only=False)
        reloaded.load_state_dict(saved["model_state_dict"])
        probs_reload, _, _ = predict(reloaded, test["x"], test["y"], mean, std, weights, torch.device(args.device))
        if not np.array_equal(probs, probs_reload):
            raise AssertionError(f"Checkpoint roundtrip is not exact: max diff={np.max(np.abs(probs - probs_reload))}")

        elapsed = time.time() - started
        metrics_record = {
            "run_id": out.name,
            "status": "complete",
            "experiment": "B3_CNN_LSTM",
            "dataset": "kayak_phase_v2_four_20260912",
            "protocol_version": "cnn-lstm-four-nested-loso-v1-20260916",
            "seed": args.seed,
            "test_person": args.test_person,
            "test_athlete": args.test_person,
            "train_people": train_people,
            "selected_hidden_size": selected["hidden_size"],
            "selected_learning_rate": selected["learning_rate"],
            "selected_candidate_index": selected["candidate_index"],
            "selected_mean_inner_macro_f1": selected["mean_inner_macro_f1"],
            "selected_inner_best_epochs": selected_epochs,
            "outer_refit_epochs": refit_epochs,
            "parameter_count": parameter_count(selected["hidden_size"]),
            "test_loss": test_loss,
            "metrics": test_metrics,
            **{key: test_metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1", "support")},
            "normalization": outer_norm,
            "class_counts": counts.tolist(),
            "class_weights": weights_np.tolist(),
            "evaluation_support": int(valid.sum()),
            "manifest_valid_samples_before_windowing": int(rows_by_name[args.test_person]["valid_samples"]),
            "support_matches_data_contract": int(test_metrics["support"]) == int(valid.sum()),
            "july_used": False,
            "device": environment,
            "elapsed_seconds": elapsed,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "trainable_parameters": parameter_count(selected["hidden_size"]),
            "frozen_parameters": 0,
            "manifest_sha256": common.sha(common.MANIFEST),
            "protocol_sha256": sha256(PROTOCOL),
            "source_hashes": source_hashes,
            "checkpoint_roundtrip_exact": True,
        }
        if not metrics_record["support_matches_data_contract"]:
            raise AssertionError("Evaluation support does not match the frozen windowed data contract")
        dump_json(out / "metrics.json", metrics_record)
        write_csv(
            out / "metrics.csv",
            [{
                "run_id": out.name,
                "seed": args.seed,
                "test_person": args.test_person,
                "selected_hidden_size": selected["hidden_size"],
                "selected_learning_rate": selected["learning_rate"],
                "selected_mean_inner_macro_f1": selected["mean_inner_macro_f1"],
                "outer_refit_epochs": refit_epochs,
                "test_loss": test_loss,
                **{key: test_metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1", "support")},
            }],
        )
        (out / "summary.txt").write_text(
            f"B3 CNN-LSTM complete\nseed={args.seed}\ntest_person={args.test_person}\n"
            f"hidden_size={selected['hidden_size']}\nlearning_rate={selected['learning_rate']}\n"
            f"macro_f1={test_metrics['macro_f1']:.9f}\naccuracy={test_metrics['accuracy']:.9f}\n"
        )
        (out / "nvidia_smi_end.txt").write_text(run_text(["nvidia-smi"]) + "\n")
        status = "complete"
        print(json.dumps({"status": status, "run_id": out.name, "metrics": test_metrics}, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        failure = {
            "status": status,
            "run_id": out.name,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.time() - started,
        }
        dump_json(out / "failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
