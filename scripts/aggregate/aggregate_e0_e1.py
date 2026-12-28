#!/usr/bin/env python3
"""Aggregate completed E0/E1 runs into traceable paper CSV tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_FILES = [
    "config.yaml", "command.txt", "git_commit.txt", "environment.txt", "metrics.json",
    "metrics.csv", "train.log", "summary.md", "checkpoints/last.pt",
    "checkpoints/best_val.pt", "predictions/test_predictions.csv",
    "figures/data/confusion_matrix.csv", "figures/data/per_class_metrics.csv",
    "artifacts/efficiency.json", "artifacts/split_manifest.json",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def mean_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def main() -> int:
    args = parse_args()
    root = args.project_root.resolve()
    manifest = json.loads((root / "data/manifests/kayak_phase_v1/frozen_manifest.json").read_text())
    quality = {x["athlete_id"]: x["sync_quality_tier"] for x in manifest["sessions"]}
    run_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    metrics_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for run_dir in sorted((root / "runs").iterdir()):
        path = run_dir / "metrics.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        if payload.get("status") != "completed" or payload.get("seed") != args.seed:
            continue
        experiment = str(payload.get("experiment", ""))
        if not (experiment.startswith("E0 ") or experiment.startswith("E1 ")):
            continue
        for relative in REQUIRED_FILES:
            if not (run_dir / relative).exists():
                failures.append(f"{run_dir.name}: missing {relative}")
        athlete = payload["test_athlete"]
        if experiment.startswith("E0 "):
            variants = {
                "E0_majority": payload["models"]["majority"],
                "E0_raw_imu_tcn": payload["models"]["raw_imu_tcn"],
            }
        else:
            variants = {
                "E1_frozen_slip_linear_100hz": payload["sample_level_100hz"],
                "E1_frozen_slip_linear_patch": payload["patch_level"],
            }
        efficiency = json.loads((run_dir / "artifacts/efficiency.json").read_text())
        frozen_parameters = int(efficiency.get("frozen_encoder_parameters", 0))
        trainable_parameters = int(efficiency.get(
            "trainable_parameters", efficiency.get("trainable_linear_parameters", 0)
        ))
        for variant, metrics in variants.items():
            row = {
                "run_id": run_dir.name,
                "experiment": variant,
                "dataset": payload["dataset_version"],
                "seed": args.seed,
                "test_athlete": athlete,
                "sync_quality_tier": quality[athlete],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "best_val_metric": payload["best_val_metric"],
                "checkpoint": payload["official_checkpoint"],
                "elapsed_seconds": payload["elapsed_seconds"],
                "peak_gpu_memory_mb": efficiency.get("peak_gpu_memory_mb", ""),
                "trainable_parameters": trainable_parameters,
                "frozen_parameters": frozen_parameters,
                "total_parameters": int(efficiency.get(
                    "total_parameters", frozen_parameters + trainable_parameters
                )),
                "elapsed_scope": (
                    "nested_training_and_test_excluding_shared_feature_cache"
                    if experiment.startswith("E1 ") else "nested_training_and_test"
                ),
            }
            run_rows.append(row)
            metrics_by_key[(variant, athlete)] = row
    if failures:
        raise RuntimeError("run artifact validation failed:\n" + "\n".join(failures))
    required_variants = {"E0_majority", "E0_raw_imu_tcn", "E1_frozen_slip_linear_100hz", "E1_frozen_slip_linear_patch"}
    for variant in required_variants:
        count = sum(row["experiment"] == variant for row in run_rows)
        if count != 7:
            raise RuntimeError(f"{variant}: expected 7 completed folds, got {count}")

    aggregate_path = root / "experiments/aggregate_results.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(run_rows[0]))
        writer.writeheader(); writer.writerows(run_rows)

    summary_rows: list[dict[str, Any]] = []
    for variant in sorted(required_variants):
        rows = [x for x in run_rows if x["experiment"] == variant]
        summary: dict[str, Any] = {"experiment": variant, "cohort": "all_7", "athlete_count": len(rows), "seed": args.seed}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
            summary[f"{metric}_mean"], summary[f"{metric}_std"] = mean_std([float(x[metric]) for x in rows])
        summary["run_ids"] = ";".join(x["run_id"] for x in rows)
        summary_rows.append(summary)
    main_path = root / "paper/results/main_results.csv"
    with main_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)

    robustness: list[dict[str, Any]] = []
    for variant in sorted(required_variants):
        for cohort, allowed in (("all_7", {x["athlete_id"] for x in manifest["sessions"]}),
                                ("high_sync_test_only", {k for k, v in quality.items() if v == "high"})):
            rows = [x for x in run_rows if x["experiment"] == variant and x["test_athlete"] in allowed]
            mean, std = mean_std([float(x["macro_f1"]) for x in rows])
            robustness.append({
                "experiment": variant, "seed": args.seed, "cohort": cohort,
                "athlete_count": len(rows), "macro_f1_mean": mean, "macro_f1_std": std,
                "note": "high_sync_test_only excludes low-quality test folds but does not retrain without those athletes" if cohort != "all_7" else "",
                "run_ids": ";".join(x["run_id"] for x in rows),
            })
    with (root / "paper/results/robustness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(robustness[0]))
        writer.writeheader(); writer.writerows(robustness)

    efficiency_rows: list[dict[str, Any]] = []
    for row in run_rows:
        if row["experiment"] in {"E0_raw_imu_tcn", "E1_frozen_slip_linear_100hz"}:
            efficiency_rows.append({key: row[key] for key in (
                "run_id", "experiment", "seed", "test_athlete", "elapsed_seconds", "elapsed_scope",
                "peak_gpu_memory_mb", "trainable_parameters", "frozen_parameters", "total_parameters", "checkpoint"
            )})
    with (root / "paper/results/efficiency.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(efficiency_rows[0]))
        writer.writeheader(); writer.writerows(efficiency_rows)

    paired: list[dict[str, Any]] = []
    for athlete in quality:
        e0 = metrics_by_key[("E0_raw_imu_tcn", athlete)]
        e1 = metrics_by_key[("E1_frozen_slip_linear_100hz", athlete)]
        paired.append({
            "test_athlete": athlete, "sync_quality_tier": quality[athlete], "seed": args.seed,
            "e0_run_id": e0["run_id"], "e0_macro_f1": e0["macro_f1"],
            "e1_run_id": e1["run_id"], "e1_macro_f1": e1["macro_f1"],
            "e1_minus_e0_macro_f1": float(e1["macro_f1"]) - float(e0["macro_f1"]),
        })
    with (root / "paper/results/e0_e1_paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader(); writer.writerows(paired)
    differences = [x["e1_minus_e0_macro_f1"] for x in paired]
    diff_mean, diff_std = mean_std(differences)
    (root / "paper/results/e0_e1_summary.md").write_text(
        "# E0/E1 seed 42 aggregate\n\n"
        f"- Dataset: `{manifest['dataset_version']}`\n"
        f"- Completed outer folds: E0=7, E1=7.\n"
        f"- E1(100 Hz) − E0 paired Macro-F1: {diff_mean:.6f} ± {diff_std:.6f}.\n"
        "- Full values are generated from run `metrics.json` files; no log values were copied manually.\n"
        "- `high_sync_test_only` is a test-cohort sensitivity view, not a retraining experiment.\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "PASS", "run_rows": len(run_rows),
                      "paired_difference_mean": diff_mean,
                      "paired_difference_std": diff_std}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
