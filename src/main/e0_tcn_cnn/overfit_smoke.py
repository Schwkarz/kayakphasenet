#!/usr/bin/env python3
"""Overfit a tiny, high-sync-quality subset with the E0 Raw-IMU TCN."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--e0-script", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--athlete", default="甲")
    parser.add_argument("--windows-per-class", type=int, default=2)
    parser.add_argument("--window-samples", type=int, default=400)
    parser.add_argument("--stride-samples", type=int, default=100)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--target-accuracy", type=float, default=0.98)
    parser.add_argument("--target-macro-f1", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_e0(path: Path):
    spec = importlib.util.spec_from_file_location("train_e0_for_smoke", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def select_windows(
    phase: np.ndarray,
    valid: np.ndarray,
    width: int,
    stride: int,
    per_class: int,
    threshold: float,
) -> list[int]:
    candidates: list[tuple[int, np.ndarray]] = []
    for start in range(0, len(phase) - width + 1, stride):
        window_valid = valid[start : start + width]
        if float(window_valid.mean()) < threshold:
            continue
        labels = phase[start : start + width]
        fractions = np.array([(labels == cls).mean() for cls in range(1, 5)])
        candidates.append((start, fractions))

    selected: list[int] = []
    for class_index in range(4):
        ranked = sorted(candidates, key=lambda item: (-item[1][class_index], item[0]))
        added = 0
        for start, fractions in ranked:
            if fractions[class_index] <= 0:
                continue
            if start in selected:
                continue
            if any(abs(start - old) < width for old in selected):
                continue
            selected.append(start)
            added += 1
            if added == per_class:
                break
        if added < per_class:
            raise RuntimeError(f"cannot select {per_class} non-overlapping windows for phase {class_index + 1}")
    return sorted(selected)


def metrics(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    model.eval()
    with torch.inference_mode():
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        pred = logits.argmax(dim=1).cpu().numpy().reshape(-1)
    truth = y.cpu().numpy().reshape(-1)
    mask = truth != -100
    return {
        "loss_unweighted": float(loss.item()),
        "accuracy": float(accuracy_score(truth[mask], pred[mask])),
        "macro_f1": float(f1_score(truth[mask], pred[mask], labels=np.arange(4), average="macro", zero_division=0)),
    }


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    matched = [row for row in manifest["sessions"] if row["athlete_id"] == args.athlete]
    if len(matched) != 1:
        raise ValueError(f"expected exactly one session for athlete {args.athlete}, got {len(matched)}")
    session = matched[0]
    if session.get("sync_quality_tier") != "high" or session.get("sync_quality_status") != "passed":
        raise ValueError("overfit smoke requires a high-quality, passed sync session")

    with np.load(session["aligned_npz"], allow_pickle=False) as data:
        imu = np.asarray(data["imu"], dtype=np.float32)
        phase = np.asarray(data["phase_id"], dtype=np.int64)
        valid = np.asarray(data["valid_supervision"], dtype=bool)
    starts = select_windows(
        phase, valid, args.window_samples, args.stride_samples,
        args.windows_per_class, args.min_valid_fraction,
    )
    x_np = np.stack([imu[start : start + args.window_samples].T for start in starts])
    y_np = np.stack([phase[start : start + args.window_samples] - 1 for start in starts])
    valid_np = np.stack([valid[start : start + args.window_samples] for start in starts])
    y_np[~valid_np] = -100

    selected_samples = np.transpose(x_np, (0, 2, 1)).reshape(-1, 6)
    mean = selected_samples.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = selected_samples.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    x_np = (x_np - mean[None, :, None]) / std[None, :, None]
    x = torch.from_numpy(x_np).float().to(device)
    y = torch.from_numpy(y_np).long().to(device)

    counts = np.bincount(y_np[y_np >= 0], minlength=4).astype(np.float64)
    if np.any(counts == 0):
        raise RuntimeError(f"selected subset misses a class: {counts.tolist()}")
    weights = counts.sum() / (4.0 * counts)
    weights /= weights.mean()

    e0 = load_e0(args.e0_script.resolve())
    model = e0.RawImuTCN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        ignore_index=-100,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)

    history: list[dict[str, float | int]] = []
    initial = metrics(model, x, y)
    history.append({"step": 0, **initial})
    final = initial
    reached_step: int | None = None
    for step in range(1, args.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.max_steps:
            final = metrics(model, x, y)
            history.append({"step": step, **final})
            print(f"step={step:04d} loss={final['loss_unweighted']:.6f} "
                  f"accuracy={final['accuracy']:.4f} macro_f1={final['macro_f1']:.4f}")
            if final["accuracy"] >= args.target_accuracy and final["macro_f1"] >= args.target_macro_f1:
                reached_step = step
                break

    passed = reached_step is not None and final["loss_unweighted"] < initial["loss_unweighted"] * 0.20
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "learning_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    torch.save(
        {"model_state_dict": model.state_dict(), "mean": mean, "std": std, "selected_starts": starts},
        args.output_dir / "tiny_overfit_checkpoint.pt",
    )
    summary = {
        "test_type": "tiny_sample_overfit_smoke",
        "status": "PASS" if passed else "FAIL",
        "diagnostic_only": True,
        "not_a_generalization_metric": True,
        "manifest": str(args.manifest.resolve()),
        "dataset_version": manifest["dataset_version"],
        "athlete_id": args.athlete,
        "session_id": session["session_id"],
        "sync_quality_tier": session["sync_quality_tier"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed": args.seed,
        "window_samples": args.window_samples,
        "selected_window_starts": starts,
        "window_count": len(starts),
        "valid_sample_count": int((y_np >= 0).sum()),
        "class_counts": counts.astype(int).tolist(),
        "class_weights": weights.tolist(),
        "initial_metrics": initial,
        "final_metrics": final,
        "target_accuracy": args.target_accuracy,
        "target_macro_f1": args.target_macro_f1,
        "loss_reduction_fraction": float(1.0 - final["loss_unweighted"] / initial["loss_unweighted"]),
        "steps_completed": int(history[-1]["step"]),
        "target_reached_step": reached_step,
    }
    (args.output_dir / "overfit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
