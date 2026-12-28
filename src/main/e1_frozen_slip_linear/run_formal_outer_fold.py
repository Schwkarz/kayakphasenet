#!/usr/bin/env python3
"""Run one formal outer LOSO fold for E1 using nested C selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--e1-script", type=Path, required=True)
    p.add_argument("--cache-manifest", type=Path, required=True)
    p.add_argument("--test-athlete", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--c-grid", type=float, nargs="+", default=[0.001, 0.01, 0.1, 1.0, 10.0])
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("e1_base_formal", path.resolve())
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any, e1: Any) -> None:
    path.write_text(
        json.dumps(e1.json_ready(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_cache(cache_payload: dict[str, Any], athlete: str, mode: str) -> dict[str, Any]:
    matches = [x for x in cache_payload["entries"] if x["athlete_id"] == athlete and x["mode"] == mode]
    if len(matches) != 1:
        raise ValueError(f"expected one cache entry for {athlete}/{mode}, got {len(matches)}")
    entry = matches[0]
    path = Path(entry["path"])
    if not path.is_file() or sha256(path) != entry["sha256"]:
        raise ValueError(f"cache integrity failure: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {
            "entry": entry,
            "features": np.asarray(data["features"], dtype=np.float32),
            "patch_labels": np.asarray(data["patch_labels"], dtype=np.int64),
            "sample_labels": np.asarray(data["sample_labels"], dtype=np.int64),
            "window_starts": np.asarray(data["window_starts"], dtype=np.int64),
            "session_id": str(data["session_id"]),
        }


def flatten_valid(items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features = np.concatenate([x["features"] for x in items], axis=0)
    labels = np.concatenate([x["patch_labels"] for x in items], axis=0)
    mask = labels != -100
    return features[mask], labels[mask]


def save_checkpoint(path: Path, model: LogisticRegression, scaler: StandardScaler,
                    args: argparse.Namespace, best_c: float, cache: dict[str, Any],
                    stage: str) -> None:
    torch.save({
        "model_state_dict": {
            "coef": torch.from_numpy(model.coef_.copy()),
            "intercept": torch.from_numpy(model.intercept_.copy()),
            "classes": torch.from_numpy(model.classes_.copy()),
        },
        "optimizer_state_dict": None,
        "scheduler_state_dict": None,
        "optimizer_note": "scikit-learn LogisticRegression does not expose resumable LBFGS state",
        "epoch": None,
        "global_step": None,
        "metric": {"name": "nested_mean_val_macro_f1", "value": None},
        "config": vars(args),
        "random_seed": args.seed,
        "best_C": best_c,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "checkpoint_stage": stage,
        "cache_manifest": str(args.cache_manifest.resolve()),
        "cache_checkpoint_sha256": cache["checkpoint_sha256"],
    }, path)


def plot_outputs(output: Path, history: list[dict[str, Any]], aggregate: list[dict[str, Any]],
                 matrix: np.ndarray, phase_names: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.semilogx([x["C"] for x in aggregate], [x["mean_val_macro_f1"] for x in aggregate], marker="o")
    ax.set_xlabel("Logistic regression C")
    ax.set_ylabel("Mean inner-validation Macro-F1")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "figures/c_sweep.png", dpi=180)
    fig.savefig(output / "figures/c_sweep.pdf")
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
    e1 = load_module(args.e1_script)
    e1.set_seed(args.seed)
    version, sessions = e1.load_manifest(args.manifest, allow_unready=False)
    cache = json.loads(args.cache_manifest.read_text(encoding="utf-8"))
    if cache["dataset_version"] != version:
        raise ValueError("cache dataset version mismatch")
    if cache["manifest_sha256"] != sha256(args.manifest):
        raise ValueError("cache manifest hash mismatch")
    if cache["encoder_trainable_parameters"] != 0:
        raise ValueError("cache was not generated with a frozen encoder")
    athletes = sorted(x.athlete_id for x in sessions)
    if args.test_athlete not in athletes or len(set(athletes)) != 7:
        raise ValueError("formal E1 requires one of seven unique athletes")
    outer = [x for x in athletes if x != args.test_athlete]
    data_train = {athlete: load_cache(cache, athlete, "train") for athlete in outer}
    data_eval = {athlete: load_cache(cache, athlete, "eval") for athlete in athletes}
    history: list[dict[str, Any]] = []
    for val_athlete in outer:
        train_items = [data_train[x] for x in outer if x != val_athlete]
        x_train, y_train = flatten_valid(train_items)
        x_val, y_val = flatten_valid([data_eval[val_athlete]])
        scaler = StandardScaler().fit(x_train)
        x_train_scaled = scaler.transform(x_train)
        x_val_scaled = scaler.transform(x_val)
        for c_value in args.c_grid:
            model = LogisticRegression(
                C=c_value, class_weight="balanced", max_iter=args.max_iter,
                solver="lbfgs", random_state=args.seed,
            )
            model.fit(x_train_scaled, y_train)
            pred = model.predict(x_val_scaled)
            metrics = e1.classification_metrics(y_val, pred)
            classes = list(metrics["per_class"].values())
            row = {
                "stage": "inner_validation",
                "inner_val_athlete": val_athlete,
                "C": c_value,
                "iterations": int(np.max(model.n_iter_)),
                "accuracy": metrics["accuracy"],
                "precision": float(np.mean([x["precision"] for x in classes])),
                "recall": float(np.mean([x["recall"] for x in classes])),
                "f1": float(np.mean([x["f1"] for x in classes])),
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            }
            history.append(row)
            print(json.dumps(e1.json_ready(row), ensure_ascii=False), flush=True)

    aggregate: list[dict[str, Any]] = []
    for c_value in sorted(args.c_grid):
        scores = [x["macro_f1"] for x in history if float(x["C"]) == float(c_value)]
        aggregate.append({
            "C": c_value,
            "mean_val_macro_f1": float(np.mean(scores)),
            "std_val_macro_f1": float(np.std(scores)),
            "fold_scores": scores,
        })
    selected = max(aggregate, key=lambda x: (x["mean_val_macro_f1"], -x["C"]))
    best_c = float(selected["C"])

    x_train, y_train = flatten_valid([data_train[x] for x in outer])
    test = data_eval[args.test_athlete]
    x_test, y_test = flatten_valid([test])
    scaler = StandardScaler().fit(x_train)
    final_model = LogisticRegression(
        C=best_c, class_weight="balanced", max_iter=args.max_iter,
        solver="lbfgs", random_state=args.seed,
    )
    final_model.fit(scaler.transform(x_train), y_train)
    patch_pred = final_model.predict(scaler.transform(x_test))
    patch_prob = final_model.predict_proba(scaler.transform(x_test))
    patch_metrics = e1.classification_metrics(y_test, patch_pred)

    features = test["features"]
    patch_labels = test["patch_labels"]
    sample_labels = test["sample_labels"]
    all_patch_prob = final_model.predict_proba(
        scaler.transform(features.reshape(-1, features.shape[-1]))
    ).reshape(features.shape[0], features.shape[1], 4)
    all_patch_pred = all_patch_prob.argmax(axis=2)
    sample_prob = np.repeat(all_patch_prob, cache["patch_size"], axis=1)
    sample_pred = sample_prob.argmax(axis=2)
    sample_mask = sample_labels != -100
    sample_true_valid = sample_labels[sample_mask]
    sample_pred_valid = sample_pred[sample_mask]
    sample_metrics = e1.classification_metrics(sample_true_valid, sample_pred_valid)

    official = output / "checkpoints/last.pt"
    save_checkpoint(official, final_model, scaler, args, best_c, cache, "final_refit_all_six")
    save_checkpoint(output / "checkpoints/best_val.pt", final_model, scaler, args, best_c, cache,
                    "selected_by_six_inner_folds_then_refit_all_six")
    with (output / "artifacts/e1_linear_probe.pkl").open("wb") as f:
        pickle.dump({"scaler": scaler, "classifier": final_model, "best_C": best_c,
                     "phase_names": e1.PHASE_NAMES, "cache_manifest": cache}, f)

    patch_rows: list[dict[str, Any]] = []
    valid_patch_positions = np.argwhere(patch_labels != -100)
    flat_valid_index = 0
    embedding_ids: list[str] = []
    for window_index, patch_index in valid_patch_positions:
        truth = int(patch_labels[window_index, patch_index])
        prediction = int(patch_pred[flat_valid_index])
        probability = patch_prob[flat_valid_index]
        absolute_sample = int(test["window_starts"][window_index] + patch_index * cache["patch_size"])
        sample_id = f"{test['session_id']}:{absolute_sample}:patch"
        embedding_ids.append(sample_id)
        patch_rows.append({
            "sample_id": sample_id,
            "subject_id": args.test_athlete,
            "session_id": test["session_id"],
            "window_index": int(window_index),
            "patch_index": int(patch_index),
            "absolute_sample_index": absolute_sample,
            "ground_truth": truth,
            "prediction": prediction,
            "confidence": float(probability[prediction]),
            **{f"probability_{e1.PHASE_NAMES[i]}": float(probability[i]) for i in range(4)},
            "split": "test",
            "checkpoint": str(official),
            "run_id": args.run_id,
        })
        flat_valid_index += 1

    sample_rows: list[dict[str, Any]] = []
    for window_index, offset in np.argwhere(sample_mask):
        truth = int(sample_labels[window_index, offset])
        prediction = int(sample_pred[window_index, offset])
        probability = sample_prob[window_index, offset]
        absolute_sample = int(test["window_starts"][window_index] + offset)
        sample_rows.append({
            "sample_id": f"{test['session_id']}:{absolute_sample}",
            "subject_id": args.test_athlete,
            "session_id": test["session_id"],
            "window_index": int(window_index),
            "sample_offset": int(offset),
            "absolute_sample_index": absolute_sample,
            "ground_truth": truth,
            "prediction": prediction,
            "confidence": float(probability[prediction]),
            **{f"probability_{e1.PHASE_NAMES[i]}": float(probability[i]) for i in range(4)},
            "split": "test",
            "checkpoint": str(official),
            "run_id": args.run_id,
        })

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    with (output / "figures/data/c_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["C", "mean_val_macro_f1", "std_val_macro_f1"])
        writer.writeheader(); writer.writerows([{k: x[k] for k in writer.fieldnames} for x in aggregate])
    for name, rows in (("test_predictions.csv", sample_rows), ("test_patch_predictions.csv", patch_rows)):
        with (output / "predictions" / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(
        output / "predictions/test_predictions.npz",
        sample_true=sample_labels, sample_pred=sample_pred, sample_probabilities=sample_prob,
        patch_true=patch_labels, patch_pred=all_patch_pred, patch_probabilities=all_patch_prob,
        window_starts=test["window_starts"],
    )
    np.savez_compressed(
        output / "artifacts/test_embeddings.npz",
        embeddings=x_test.astype(np.float32), labels=y_test.astype(np.int64),
        sample_ids=np.asarray(embedding_ids),
    )
    matrix = np.asarray(sample_metrics["confusion_matrix"], dtype=np.int64)
    np.savetxt(output / "figures/data/confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    with (output / "figures/data/per_class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for name in e1.PHASE_NAMES:
            writer.writerow({"class": name, **sample_metrics["per_class"][name]})
    elapsed = time.time() - started
    metrics_payload = {
        "status": "completed",
        "run_id": args.run_id,
        "experiment": "E1 Frozen SLIP + Linear",
        "dataset_version": version,
        "test_athlete": args.test_athlete,
        "seed": args.seed,
        "protocol": "outer_7fold_loso_with_6_inner_leave_one_athlete_C_selection",
        "inner_validation_athletes": outer,
        "candidates": history,
        "aggregate_c_selection": aggregate,
        "best_C": best_c,
        "best_val_metric": selected["mean_val_macro_f1"],
        "test_metric": sample_metrics["macro_f1"],
        "patch_level": patch_metrics,
        "sample_level_100hz": sample_metrics,
        "official_checkpoint": str(official),
        "cache_manifest": str(args.cache_manifest.resolve()),
        "elapsed_seconds": elapsed,
    }
    write_json(output / "metrics.json", metrics_payload, e1)
    write_json(output / "artifacts/efficiency.json", {
        "frozen_encoder_parameters": cache["encoder_total_parameters"],
        "trainable_linear_parameters": int(final_model.coef_.size + final_model.intercept_.size),
        "elapsed_seconds_excluding_shared_feature_extraction": elapsed,
        "device_for_feature_cache": args.device,
        "classifier_iterations": final_model.n_iter_,
    }, e1)
    write_json(output / "artifacts/split_manifest.json", {
        "dataset_version": version,
        "test_athlete": args.test_athlete,
        "outer_train_athletes": outer,
        "inner_validation_athletes": outer,
        "test_session": test["session_id"],
        "cache_entries": [x["entry"] for x in data_train.values()] + [test["entry"]],
    }, e1)
    plot_outputs(output, history, aggregate, matrix, e1.PHASE_NAMES)
    summary = f"""# {args.run_id}\n\n- 状态：completed\n- 论文类别：baseline comparison\n- 目的：检验冻结 SLIP 表征是否可被线性分离。\n- 数据：{version}；外层测试运动员 `{args.test_athlete}`。\n- 划分：外层 LOSO；其余 6 人逐人作为内层验证，并以 6 折平均 Macro-F1 选择 C；测试标签只评估一次。\n- 模型：Frozen SLIP Sensor Encoder + balanced LogisticRegression；seed={args.seed}。\n- 候选 C：{args.c_grid}；选中 C={best_c}。\n- 最佳平均内层 Macro-F1：{selected['mean_val_macro_f1']:.6f}。\n- 最终 patch-level Macro-F1：{patch_metrics['macro_f1']:.6f}。\n- 最终 100 Hz Macro-F1：{sample_metrics['macro_f1']:.6f}；Accuracy：{sample_metrics['accuracy']:.6f}。\n- 正式 checkpoint：`{official}`。\n- embedding：`{output / 'artifacts/test_embeddings.npz'}`。\n- 异常：无。若测试人为庚或乙，需保留 low phase-support 科学限制。\n- 结论：该折可用于 E1 汇总；需完成 7 折并与 E0 做逐运动员配对比较。\n- 下一步：聚合 E0/E1 全部外层折，并生成全量与同步质量敏感性表。\n"""
    (output / "summary.md").write_text(summary, encoding="utf-8")
    print(json.dumps({"status": "completed", "run_id": args.run_id,
                      "test_macro_f1": sample_metrics["macro_f1"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
