#!/usr/bin/env python3
"""Aggregate the 12 independently audited B3 CNN-LSTM runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
RUNS = ROOT / "runs"
PRIMARY_DIR = ROOT / "paper/results/20260914_four_gold_primary_v3_microf1"
DEFAULT_OUTPUT = ROOT / "paper/results/20260916_external_baseline_cnn_lstm"
PEOPLE = ["甲", "乙", "丙", "丁"]
SEEDS = [42, 43, 44]
METRICS = [
    "macro_f1", "micro_f1", "balanced_accuracy", "accuracy", "segmental_f1_at_10",
    "segmental_f1_at_25", "segmental_f1_at_50", "edit_score", "boundary_f1_at_100ms",
    "boundary_f1_at_200ms", "boundary_f1_at_400ms", "illegal_transition_rate",
    "predicted_to_true_segment_ratio",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(rows: list[dict], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def load_runs() -> tuple[list[dict], dict]:
    chosen = {}
    source_hashes = {}
    for path in RUNS.glob("*/metrics.json"):
        try:
            metrics = json.loads(path.read_text())
        except Exception:
            continue
        run = path.parent
        if (
            metrics.get("status") != "complete"
            or metrics.get("experiment") != "B3_CNN_LSTM"
            or metrics.get("protocol_version") != "cnn-lstm-four-nested-loso-v1-20260916"
            or not (run / "artifacts/AUDIT_PASSED").is_file()
        ):
            continue
        key = (int(metrics["seed"]), metrics["test_person"])
        if key in chosen:
            raise AssertionError(f"Duplicate audited formal run for {key}: {chosen[key][0]} and {run}")
        temporal_path = run / "artifacts/temporal_metrics.json"
        temporal = json.loads(temporal_path.read_text())
        row = {
            "experiment": "B3_CNN_LSTM",
            "seed": key[0],
            "test_athlete": key[1],
            "run_id": run.name,
            "macro_f1": metrics["macro_f1"],
            "micro_f1": metrics["micro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "accuracy": metrics["accuracy"],
            "inner_val_macro_f1": metrics["selected_mean_inner_macro_f1"],
            "segmental_f1_at_10": temporal["segmental"]["f1_at_10"]["f1"],
            "segmental_f1_at_25": temporal["segmental"]["f1_at_25"]["f1"],
            "segmental_f1_at_50": temporal["segmental"]["f1_at_50"]["f1"],
            "edit_score": temporal["edit_score"],
            "boundary_f1_at_100ms": temporal["boundary"]["at_100ms"]["f1"],
            "boundary_f1_at_200ms": temporal["boundary"]["at_200ms"]["f1"],
            "boundary_f1_at_400ms": temporal["boundary"]["at_400ms"]["f1"],
            "illegal_transition_rate": temporal["structure"]["illegal_transition_rate"],
            "predicted_to_true_segment_ratio": temporal["structure"]["predicted_to_true_segment_ratio"],
            "selected_hidden_size": metrics["selected_hidden_size"],
            "selected_learning_rate": metrics["selected_learning_rate"],
            "outer_refit_epochs": metrics["outer_refit_epochs"],
            "trainable_parameters": metrics["trainable_parameters"],
            "frozen_parameters": 0,
            "elapsed_seconds": metrics["elapsed_seconds"],
            "peak_gpu_memory_bytes": metrics["peak_gpu_memory_bytes"],
            "checkpoint": str(run / "checkpoints/last.pt"),
        }
        for phase, values in metrics["metrics"]["per_class"].items():
            row[f"f1_{phase}"] = values["f1"]
        chosen[key] = (run, row)
        source_hashes[run.name] = {
            "metrics_json": sha256(path),
            "temporal_metrics_json": sha256(temporal_path),
            "audit_json": sha256(run / "artifacts/audit.json"),
            "last_checkpoint": sha256(run / "checkpoints/last.pt"),
            "predictions": sha256(run / "predictions/test_predictions.npz"),
        }
    expected = {(seed, person) for seed in SEEDS for person in PEOPLE}
    if set(chosen) != expected:
        raise AssertionError(f"Formal audited matrix incomplete; missing={sorted(expected - set(chosen))}, extra={sorted(set(chosen) - expected)}")
    rows = [chosen[(seed, person)][1] for seed in SEEDS for person in PEOPLE]
    return rows, source_hashes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, sources = load_runs()
    write_csv(output / "per_run_results.csv", rows)

    per_seed = []
    for seed in SEEDS:
        group = [row for row in rows if row["seed"] == seed]
        item = {"experiment": "B3_CNN_LSTM", "seed": seed, "subjects": len(group)}
        for metric in METRICS:
            item[metric] = mean(group, metric)
        item["inner_val_macro_f1"] = mean(group, "inner_val_macro_f1")
        for phase in ["entry_catch", "pull_drive", "exit_release", "recovery"]:
            item[f"f1_{phase}"] = mean(group, f"f1_{phase}")
        per_seed.append(item)
    write_csv(output / "per_seed_results.csv", per_seed)

    per_subject = []
    for person in PEOPLE:
        group = [row for row in rows if row["test_athlete"] == person]
        item = {"experiment": "B3_CNN_LSTM", "test_athlete": person, "seeds": len(group)}
        for metric in METRICS:
            values = [float(row[metric]) for row in group]
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_seed_sd"] = float(np.std(values, ddof=1))
        per_subject.append(item)
    write_csv(output / "per_subject_results.csv", per_subject)

    main_row = {"experiment": "B3_CNN_LSTM", "seeds": 3, "subjects": 4}
    for metric in METRICS:
        values = [float(row[metric]) for row in per_seed]
        avg = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        main_row[f"{metric}_mean"] = avg
        main_row[f"{metric}_seed_sd"] = sd
        main_row[f"{metric}_95ci_halfwidth_t_df2"] = 4.302652729911275 * sd / math.sqrt(3)
    inner_values = [float(row["inner_val_macro_f1"]) for row in per_seed]
    main_row["inner_val_macro_f1_mean"] = float(np.mean(inner_values))
    main_row["trainable_parameters_min"] = min(int(row["trainable_parameters"]) for row in rows)
    main_row["trainable_parameters_max"] = max(int(row["trainable_parameters"]) for row in rows)
    main_row["frozen_parameters"] = 0
    write_csv(output / "main_result.csv", [main_row])

    with (PRIMARY_DIR / "main_results.csv").open(encoding="utf-8-sig") as handle:
        primary_main = [row for row in csv.DictReader(handle) if row["experiment"] in ["E0", "E1", "E2"]]
    comparison = primary_main + [
        {
            "experiment": "B3_CNN_LSTM",
            "seeds": 3,
            "subjects": 4,
            "macro_f1_mean": main_row["macro_f1_mean"],
            "macro_f1_seed_sd": main_row["macro_f1_seed_sd"],
            "micro_f1_mean": main_row["micro_f1_mean"],
            "accuracy_mean": main_row["accuracy_mean"],
            "balanced_accuracy_mean": main_row["balanced_accuracy_mean"],
            "segmental_f1_at_25_mean": main_row["segmental_f1_at_25_mean"],
            "edit_score_mean": main_row["edit_score_mean"],
            "boundary_f1_at_200ms_mean": main_row["boundary_f1_at_200ms_mean"],
            "inner_val_macro_f1_mean": main_row["inner_val_macro_f1_mean"],
            "trainable_parameters": f"{main_row['trainable_parameters_min']}-{main_row['trainable_parameters_max']}",
            "frozen_parameters": 0,
        }
    ]
    write_csv(output / "comparison_with_primary_models.csv", comparison)

    with (PRIMARY_DIR / "per_run_results.csv").open(encoding="utf-8-sig") as handle:
        primary_runs = list(csv.DictReader(handle))
    paired = []
    for row in rows:
        for baseline in ["E0", "E2"]:
            match = [
                item for item in primary_runs
                if item["experiment"] == baseline and int(item["seed"]) == row["seed"] and item["test_athlete"] == row["test_athlete"]
            ]
            if len(match) != 1:
                raise AssertionError(f"Expected one matched {baseline} row for {row['seed']}/{row['test_athlete']}")
            paired.append(
                {
                    "baseline": baseline,
                    "seed": row["seed"],
                    "test_athlete": row["test_athlete"],
                    "b3_macro_f1": row["macro_f1"],
                    "baseline_macro_f1": float(match[0]["macro_f1"]),
                    "b3_minus_baseline_macro_f1": float(row["macro_f1"]) - float(match[0]["macro_f1"]),
                    "b3_f1_at_25": row["segmental_f1_at_25"],
                    "baseline_f1_at_25": float(match[0]["segmental_f1_at_25"]),
                    "b3_minus_baseline_f1_at_25": float(row["segmental_f1_at_25"]) - float(match[0]["segmental_f1_at_25"]),
                }
            )
    write_csv(output / "paired_with_e0_e2.csv", paired)
    paired_seed = []
    for baseline in ["E0", "E2"]:
        for seed in SEEDS:
            group = [row for row in paired if row["baseline"] == baseline and row["seed"] == seed]
            paired_seed.append(
                {
                    "baseline": baseline,
                    "seed": seed,
                    "subjects": 4,
                    "b3_minus_baseline_macro_f1": mean(group, "b3_minus_baseline_macro_f1"),
                    "b3_minus_baseline_f1_at_25": mean(group, "b3_minus_baseline_f1_at_25"),
                }
            )
    write_csv(output / "paired_with_e0_e2_by_seed.csv", paired_seed)

    selections = Counter((int(row["selected_hidden_size"]), float(row["selected_learning_rate"])) for row in rows)
    selection_rows = [
        {"hidden_size": hidden, "learning_rate": learning_rate, "outer_runs_selected": count}
        for (hidden, learning_rate), count in sorted(selections.items())
    ]
    write_csv(output / "selection_frequency.csv", selection_rows)
    dump(output / "source_hashes.json", {
        "runs": sources,
        "primary_main_results": {"path": str(PRIMARY_DIR / "main_results.csv"), "sha256": sha256(PRIMARY_DIR / "main_results.csv")},
        "primary_per_run_results": {"path": str(PRIMARY_DIR / "per_run_results.csv"), "sha256": sha256(PRIMARY_DIR / "per_run_results.csv")},
        "aggregator": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
    })
    summary = {
        "status": "complete",
        "protocol": "cnn-lstm-four-nested-loso-v1-20260916",
        "aggregation_unit": "subject-equal within seed, then mean and sample SD across three seeds",
        "runs": 12,
        "main_result": main_row,
        "selection_frequency": selection_rows,
        "cautions": [
            "B3 is a complete-method external baseline, not a capacity-matched control.",
            "The four subjects and three seeds are small; confidence intervals are descriptive.",
            "July unlabeled recordings are excluded from training, selection, and evaluation.",
        ],
    }
    dump(output / "summary.json", summary)
    print(json.dumps({"status": "complete", "output": str(output), "macro_f1": main_row["macro_f1_mean"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
