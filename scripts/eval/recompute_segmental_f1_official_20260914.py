#!/usr/bin/env python3
"""Compare the locked project segmental-F1 matching order with MS-TCN order.

This script only reads saved predictions.  It does not train a model and does
not overwrite historical metrics.  The output is a versioned manuscript data
artifact for the v2 paper revision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


THRESHOLDS = (0.10, 0.25, 0.50)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_sequences(labels, predictions, timestamps):
    labels = np.asarray(labels).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)
    timestamps = np.asarray(timestamps).reshape(-1)
    sequences = []
    current_y, current_p, current_t = [], [], []
    last_timestamp = None
    for label, prediction, timestamp in zip(labels, predictions, timestamps):
        valid = label >= 0 and 0 <= prediction < 4
        contiguous = (
            last_timestamp is not None
            and 0 < float(timestamp - last_timestamp) <= 15.0
        )
        if not valid or (current_y and not contiguous):
            if current_y:
                sequences.append(
                    (
                        np.asarray(current_y),
                        np.asarray(current_p),
                        np.asarray(current_t),
                    )
                )
            current_y, current_p, current_t = [], [], []
        if valid:
            current_y.append(int(label))
            current_p.append(int(prediction))
            current_t.append(float(timestamp))
            last_timestamp = float(timestamp)
        else:
            last_timestamp = None
    if current_y:
        sequences.append(
            (np.asarray(current_y), np.asarray(current_p), np.asarray(current_t))
        )
    return sequences


def segments(values):
    values = np.asarray(values, dtype=int)
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(values) != 0), len(values)]
    return [
        (int(values[start]), int(start), int(end))
        for start, end in zip(cuts[:-1], cuts[1:])
    ]


def segmental_counts(sequences, threshold: float, matching_order: str):
    true_positive = 0
    false_positive = 0
    total_ground_truth = 0
    for labels, predictions, _ in sequences:
        ground_truth_segments = segments(labels)
        predicted_segments = segments(predictions)
        used = set()
        total_ground_truth += len(ground_truth_segments)
        for predicted_label, predicted_start, predicted_end in predicted_segments:
            candidates = []
            for index, (true_label, true_start, true_end) in enumerate(
                ground_truth_segments
            ):
                intersection = max(
                    0,
                    min(predicted_end, true_end)
                    - max(predicted_start, true_start),
                )
                union = max(predicted_end, true_end) - min(
                    predicted_start, true_start
                )
                iou = (
                    intersection / union
                    if union and predicted_label == true_label
                    else 0.0
                )
                candidates.append((iou, index))

            if matching_order == "project-v2":
                candidates = [item for item in candidates if item[1] not in used]
            elif matching_order != "ms-tcn-official":
                raise ValueError(matching_order)

            best_iou, best_index = max(candidates, default=(0.0, None))
            if (
                best_iou >= threshold
                and best_index is not None
                and best_index not in used
            ):
                true_positive += 1
                used.add(best_index)
            else:
                false_positive += 1

    false_negative = total_ground_truth - true_positive
    denominator = 2 * true_positive + false_positive + false_negative
    f1 = 100.0 * 2 * true_positive / denominator if denominator else 0.0
    return {
        "f1": f1,
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
    }


def write_csv(path: Path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Defaults to paper/manuscript/source_data/v2 under --root.",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output_dir = (
        args.out.resolve()
        if args.out
        else root / "paper" / "manuscript" / "source_data" / "v2"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    table_path = (
        root
        / "paper"
        / "results"
        / "20260914_four_gold_primary_v3_microf1"
        / "per_run_results.csv"
    )
    detailed_rows = []
    with table_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            run_dir = Path(row["checkpoint"]).parents[1]
            prediction_path = run_dir / "predictions" / "test_predictions.npz"
            with np.load(prediction_path) as archive:
                sequences = split_sequences(
                    archive["labels"],
                    archive["predictions"],
                    archive["timestamp_ms"],
                )
            result = {
                "experiment": row["experiment"],
                "seed": int(row["seed"]),
                "test_athlete": row["test_athlete"],
                "run_id": row["run_id"],
                "prediction_sha256": sha256(prediction_path),
            }
            for threshold in THRESHOLDS:
                suffix = str(int(threshold * 100))
                project = segmental_counts(sequences, threshold, "project-v2")
                official = segmental_counts(
                    sequences, threshold, "ms-tcn-official"
                )
                result[f"project_f1_at_{suffix}"] = project["f1"]
                result[f"official_f1_at_{suffix}"] = official["f1"]
                result[f"official_minus_project_at_{suffix}"] = (
                    official["f1"] - project["f1"]
                )
                for prefix, counts in (("project", project), ("official", official)):
                    for name in ("tp", "fp", "fn"):
                        result[f"{prefix}_{name}_at_{suffix}"] = counts[name]
            expected = float(row["segmental_f1_at_25"])
            if abs(result["project_f1_at_25"] - expected) > 1e-10:
                raise AssertionError(
                    f"Locked metric mismatch for {row['run_id']}: "
                    f"{result['project_f1_at_25']} != {expected}"
                )
            detailed_rows.append(result)

    detailed_path = output_dir / "segmental_f1_matching_comparison_per_run.csv"
    write_csv(detailed_path, detailed_rows)

    grouped = defaultdict(list)
    for row in detailed_rows:
        grouped[(row["experiment"], row["seed"])].append(row)

    seed_rows = []
    for (experiment, seed), rows in sorted(grouped.items()):
        result = {
            "experiment": experiment,
            "seed": seed,
            "subjects": len(rows),
        }
        for threshold in THRESHOLDS:
            suffix = str(int(threshold * 100))
            for key in (
                f"project_f1_at_{suffix}",
                f"official_f1_at_{suffix}",
                f"official_minus_project_at_{suffix}",
            ):
                result[key] = float(np.mean([row[key] for row in rows]))
        seed_rows.append(result)
    seed_path = output_dir / "segmental_f1_matching_comparison_per_seed.csv"
    write_csv(seed_path, seed_rows)

    experiment_rows = []
    experiments = sorted({row["experiment"] for row in seed_rows})
    for experiment in experiments:
        rows = [row for row in seed_rows if row["experiment"] == experiment]
        result = {
            "experiment": experiment,
            "seeds": len(rows),
            "subjects_per_seed": rows[0]["subjects"],
        }
        for threshold in THRESHOLDS:
            suffix = str(int(threshold * 100))
            for key in (
                f"project_f1_at_{suffix}",
                f"official_f1_at_{suffix}",
                f"official_minus_project_at_{suffix}",
            ):
                result[key] = float(np.mean([row[key] for row in rows]))
        experiment_rows.append(result)
    experiment_path = output_dir / "segmental_f1_matching_comparison_summary.csv"
    write_csv(experiment_path, experiment_rows)

    summary = {
        "status": "passed",
        "purpose": "real-prediction comparison of project-v2 and MS-TCN matching order",
        "historical_metrics_overwritten": False,
        "runs": len(detailed_rows),
        "thresholds": list(THRESHOLDS),
        "all_real_prediction_differences_zero": all(
            abs(row[f"official_minus_project_at_{int(t * 100)}"]) < 1e-12
            for row in detailed_rows
            for t in THRESHOLDS
        ),
        "source_table": str(table_path),
        "source_table_sha256": sha256(table_path),
        "outputs": {
            "per_run": str(detailed_path),
            "per_seed": str(seed_path),
            "summary": str(experiment_path),
        },
    }
    (output_dir / "segmental_f1_matching_comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
