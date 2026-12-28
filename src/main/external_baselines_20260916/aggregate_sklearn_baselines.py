#!/usr/bin/env python3
"""Aggregate audited B1/B2 runs and build the complete six-method comparison."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
RUNS = ROOT / "runs"
PRIMARY = ROOT / "paper/results/20260914_four_gold_primary_v3_microf1"
V3_SOURCE = ROOT / "paper/manuscript/source_data/v3/main_comparison.csv"
B3_RESULTS = ROOT / "paper/results/20260916_external_baseline_cnn_lstm"
DEFAULT_OUTPUT = ROOT / "paper/results/20260916_external_baselines_complete"
PEOPLE = ["甲", "乙", "丙", "丁"]
SEEDS = [42, 43, 44]
TEMPORAL_KEYS = [
    "segmental_f1_at_10", "segmental_f1_at_25", "segmental_f1_at_50", "edit_score",
    "boundary_f1_at_100ms", "boundary_f1_at_200ms", "boundary_f1_at_400ms",
    "illegal_transition_rate", "predicted_to_true_segment_ratio",
]
POINT_KEYS = ["macro_f1", "micro_f1", "balanced_accuracy", "accuracy"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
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


def load_new_runs() -> tuple[list[dict], dict]:
    chosen = {}
    hashes = {}
    for metrics_path in RUNS.glob("*/metrics.json"):
        try:
            metrics = json.loads(metrics_path.read_text())
        except Exception:
            continue
        run = metrics_path.parent
        if (
            metrics.get("status") != "complete"
            or metrics.get("protocol_version") != "sklearn-handcrafted-four-nested-loso-v1-20260916"
            or metrics.get("model") not in ["svm", "rf"]
            or not (run / "artifacts/AUDIT_PASSED").is_file()
        ):
            continue
        key = (metrics["model"], int(metrics["seed"]), metrics["test_person"])
        if key in chosen:
            raise AssertionError(f"Duplicate audited run: {key}")
        temporal_path = run / "artifacts/temporal_metrics.json"
        temporal = json.loads(temporal_path.read_text())
        row = {
            "experiment": metrics["experiment"], "model": metrics["model"], "seed": metrics["seed"],
            "test_athlete": metrics["test_person"], "run_id": run.name,
            **{key: metrics[key] for key in POINT_KEYS},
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
            "selected_candidate_index": metrics["selected_candidate_index"],
            "selected_candidate_json": json.dumps(metrics["selected_candidate"], sort_keys=True),
            "score_kind": metrics["score_kind"], "final_fit_seconds": metrics["final_fit_seconds"],
            "test_inference_seconds": metrics["test_inference_seconds"], "elapsed_seconds": metrics["elapsed_seconds"],
            "peak_rss_kib": metrics["peak_rss_kib"], "checkpoint": str(run / "checkpoints/last.joblib"),
        }
        for phase, values in metrics["metrics"]["per_class"].items():
            row[f"f1_{phase}"] = values["f1"]
        chosen[key] = row
        hashes[run.name] = {
            "metrics": sha256(metrics_path), "temporal": sha256(temporal_path),
            "audit": sha256(run / "artifacts/audit.json"), "predictions": sha256(run / "predictions/test_predictions.npz"),
            "checkpoint": sha256(run / "checkpoints/last.joblib"),
        }
    expected = {("svm", 42, person) for person in PEOPLE} | {("rf", seed, person) for seed in SEEDS for person in PEOPLE}
    if set(chosen) != expected:
        raise AssertionError(f"Incomplete B1/B2 matrix; missing={sorted(expected-set(chosen))}, extra={sorted(set(chosen)-expected)}")
    rows = [chosen[("svm", 42, person)] for person in PEOPLE] + [chosen[("rf", seed, person)] for seed in SEEDS for person in PEOPLE]
    return rows, hashes


def summarize_method(rows: list[dict], model_name: str) -> tuple[list[dict], dict]:
    group = [row for row in rows if row["model"] == model_name]
    seeds = [42] if model_name == "svm" else SEEDS
    per_seed = []
    for seed in seeds:
        seed_rows = [row for row in group if int(row["seed"]) == seed]
        item = {"model": model_name, "seed": seed, "subjects": len(seed_rows)}
        for key in POINT_KEYS + TEMPORAL_KEYS + ["inner_val_macro_f1"]:
            item[key] = mean(seed_rows, key)
        per_seed.append(item)
    main = {"model": model_name, "seeds": len(seeds), "subjects": 4, "deterministic_once": model_name == "svm"}
    for key in POINT_KEYS + TEMPORAL_KEYS + ["inner_val_macro_f1"]:
        values = [float(row[key]) for row in per_seed]
        main[f"{key}_mean"] = float(np.mean(values))
        main[f"{key}_seed_sd"] = "" if len(values) == 1 else float(np.std(values, ddof=1))
        main[f"{key}_95ci_halfwidth_t_df2"] = "" if len(values) == 1 else 4.302652729911275 * float(np.std(values, ddof=1)) / math.sqrt(3)
    return per_seed, main


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, hashes = load_new_runs()
    write_csv(output / "per_run_results.csv", rows)
    svm_seed, svm_main = summarize_method(rows, "svm")
    rf_seed, rf_main = summarize_method(rows, "rf")
    write_csv(output / "per_seed_results.csv", svm_seed + rf_seed)
    write_csv(output / "main_results_b1_b2.csv", [svm_main, rf_main])
    per_subject = []
    for model_name in ["svm", "rf"]:
        for person in PEOPLE:
            group = [row for row in rows if row["model"] == model_name and row["test_athlete"] == person]
            item = {"model": model_name, "test_athlete": person, "seeds": len(group)}
            for key in POINT_KEYS + TEMPORAL_KEYS:
                values = [float(row[key]) for row in group]
                item[f"{key}_mean"] = float(np.mean(values))
                item[f"{key}_seed_sd"] = "" if len(values) == 1 else float(np.std(values, ddof=1))
            per_subject.append(item)
    write_csv(output / "per_subject_results.csv", per_subject)

    primary_main = {row["experiment"]: row for row in read_csv(PRIMARY / "main_results.csv") if row["experiment"] in ["E0", "E1", "E2"]}
    v3 = {row["model"]: row for row in read_csv(V3_SOURCE)}
    b3 = read_csv(B3_RESULTS / "main_result.csv")[0]
    comparison = []
    for experiment in ["E0", "E1", "E2"]:
        source = primary_main[experiment]
        comparison.append(
            {
                "group": "study_configuration", "method": experiment,
                "seeds": source["seeds"], "subjects": source["subjects"],
                "macro_f1_mean": source["macro_f1_mean"], "macro_f1_seed_sd": source["macro_f1_seed_sd"],
                "accuracy_mean": source["accuracy_mean"], "segmental_f1_at_25_mean": source["segmental_f1_at_25_mean"],
                "segmental_f1_at_50_mean": v3[experiment]["segmental_f1_at_50_mean"], "edit_score_mean": source["edit_score_mean"],
                "source": str(PRIMARY / "main_results.csv"),
            }
        )
    external = [
        ("B1_RBF_SVM", svm_main),
        ("B2_RANDOM_FOREST", rf_main),
        ("B3_CNN_LSTM", b3),
    ]
    for method, source in external:
        comparison.append(
            {
                "group": "external_baseline", "method": method,
                "seeds": source["seeds"], "subjects": source["subjects"],
                "macro_f1_mean": source["macro_f1_mean"], "macro_f1_seed_sd": source["macro_f1_seed_sd"],
                "accuracy_mean": source["accuracy_mean"], "segmental_f1_at_25_mean": source["segmental_f1_at_25_mean"],
                "segmental_f1_at_50_mean": source["segmental_f1_at_50_mean"], "edit_score_mean": source["edit_score_mean"],
                "source": str(output / "main_results_b1_b2.csv") if method != "B3_CNN_LSTM" else str(B3_RESULTS / "main_result.csv"),
            }
        )
    # Present external baselines first in the paper-ready table, followed by study configurations.
    method_order = ["B1_RBF_SVM", "B2_RANDOM_FOREST", "B3_CNN_LSTM", "E0", "E1", "E2"]
    comparison.sort(key=lambda row: method_order.index(row["method"]))
    write_csv(output / "six_method_comparison.csv", comparison)

    primary_runs = read_csv(PRIMARY / "per_run_results.csv")
    paired = []
    for row in rows:
        baselines = ["E0", "E2"]
        for baseline in baselines:
            if row["model"] == "rf":
                matches = [item for item in primary_runs if item["experiment"] == baseline and int(item["seed"]) == int(row["seed"]) and item["test_athlete"] == row["test_athlete"]]
            else:
                matches = [item for item in primary_runs if item["experiment"] == baseline and item["test_athlete"] == row["test_athlete"]]
            if not matches:
                raise AssertionError("Missing paired primary rows")
            baseline_macro = float(np.mean([float(item["macro_f1"]) for item in matches]))
            baseline_f1_25 = float(np.mean([float(item["segmental_f1_at_25"]) for item in matches]))
            paired.append(
                {
                    "model": row["model"], "baseline": baseline, "seed": row["seed"], "test_athlete": row["test_athlete"],
                    "method_macro_f1": row["macro_f1"], "baseline_macro_f1": baseline_macro,
                    "method_minus_baseline_macro_f1": float(row["macro_f1"]) - baseline_macro,
                    "method_f1_at_25": row["segmental_f1_at_25"], "baseline_f1_at_25": baseline_f1_25,
                    "method_minus_baseline_f1_at_25": float(row["segmental_f1_at_25"]) - baseline_f1_25,
                    "baseline_aggregation": "matched_seed" if row["model"] == "rf" else "three_seed_subject_mean",
                }
            )
    write_csv(output / "paired_with_e0_e2.csv", paired)

    selection_rows = []
    for model_name in ["svm", "rf"]:
        count = Counter(row["selected_candidate_json"] for row in rows if row["model"] == model_name)
        for candidate, number in sorted(count.items()):
            selection_rows.append({"model": model_name, "candidate_json": candidate, "outer_runs_selected": number})
    write_csv(output / "selection_frequency.csv", selection_rows)
    source_record = {
        "runs": hashes,
        "primary_main": {"path": str(PRIMARY / "main_results.csv"), "sha256": sha256(PRIMARY / "main_results.csv")},
        "primary_per_run": {"path": str(PRIMARY / "per_run_results.csv"), "sha256": sha256(PRIMARY / "per_run_results.csv")},
        "v3_f1_at_50": {"path": str(V3_SOURCE), "sha256": sha256(V3_SOURCE)},
        "b3_main": {"path": str(B3_RESULTS / "main_result.csv"), "sha256": sha256(B3_RESULTS / "main_result.csv")},
        "aggregator": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
    }
    dump(output / "source_hashes.json", source_record)
    summary = {
        "status": "complete", "protocol": "sklearn-handcrafted-four-nested-loso-v1-20260916",
        "formal_runs": 16, "svm_deterministic_outer_runs": 4, "rf_outer_runs": 12,
        "aggregation": "subject-equal; RF seed mean and sample SD; deterministic SVM once without artificial seed SD",
        "svm": svm_main, "rf": rf_main,
        "cautions": [
            "SVM decision scores are uncalibrated and are not probabilities.",
            "B1/B2 are complete-method feature baselines, not capacity-matched controls.",
            "July recordings are excluded from training, selection, and evaluation.",
        ],
    }
    dump(output / "summary.json", summary)
    print(json.dumps({"status": "complete", "output": str(output), "svm_macro_f1": svm_main["macro_f1_mean"], "rf_macro_f1": rf_main["macro_f1_mean"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
