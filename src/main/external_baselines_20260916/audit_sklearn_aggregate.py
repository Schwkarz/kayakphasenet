#!/usr/bin/env python3
"""Independent audit of B1/B2 aggregate and six-method comparison tables."""
from __future__ import annotations

import argparse
import csv
import json
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
PEOPLE = ["甲", "乙", "丙", "丁"]
SEEDS = [42, 43, 44]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def close(a, b, tolerance=1e-10) -> bool:
    return abs(float(a) - float(b)) <= tolerance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    results = args.results.resolve()
    audit = {"status": "failed", "results": str(results), "checks": {}}
    try:
        required = [
            "per_run_results.csv", "per_seed_results.csv", "per_subject_results.csv", "main_results_b1_b2.csv",
            "six_method_comparison.csv", "paired_with_e0_e2.csv", "selection_frequency.csv", "source_hashes.json", "summary.json",
        ]
        missing = [name for name in required if not (results / name).is_file()]
        if missing:
            raise AssertionError(f"Aggregate files missing: {missing}")
        rows = read_csv(results / "per_run_results.csv")
        if len(rows) != 16 or sum(row["model"] == "svm" for row in rows) != 4 or sum(row["model"] == "rf" for row in rows) != 12:
            raise AssertionError("B1/B2 run counts invalid")
        expected = {("svm", 42, person) for person in PEOPLE} | {("rf", seed, person) for seed in SEEDS for person in PEOPLE}
        matrix = {(row["model"], int(row["seed"]), row["test_athlete"]) for row in rows}
        if matrix != expected or len({row["run_id"] for row in rows}) != 16:
            raise AssertionError("B1/B2 matrix or unique run IDs invalid")
        for row in rows:
            run = ROOT / "runs" / row["run_id"]
            if not (run / "artifacts/AUDIT_PASSED").is_file():
                raise AssertionError(f"Source run not audited: {run.name}")
            metrics = json.loads((run / "metrics.json").read_text())
            if not close(row["macro_f1"], metrics["macro_f1"]) or not close(row["accuracy"], metrics["accuracy"]):
                raise AssertionError(f"Source metric mismatch: {run.name}")
        audit["checks"]["run_matrix"] = {"runs": 16, "svm": 4, "rf": 12, "source_audits": "passed"}

        per_seed = read_csv(results / "per_seed_results.csv")
        if len(per_seed) != 4 or sum(row["model"] == "svm" for row in per_seed) != 1 or sum(row["model"] == "rf" for row in per_seed) != 3:
            raise AssertionError("Per-seed rows invalid")
        for seed_row in per_seed:
            group = [row for row in rows if row["model"] == seed_row["model"] and int(row["seed"]) == int(seed_row["seed"])]
            if len(group) != 4:
                raise AssertionError("Subject-equal group size invalid")
            for key in ["macro_f1", "accuracy", "segmental_f1_at_25", "segmental_f1_at_50", "edit_score"]:
                value = float(np.mean([float(row[key]) for row in group]))
                if not close(value, seed_row[key]):
                    raise AssertionError(f"Per-seed mean mismatch: {seed_row['model']}/{seed_row['seed']}/{key}")
        main = {row["model"]: row for row in read_csv(results / "main_results_b1_b2.csv")}
        if set(main) != {"svm", "rf"}:
            raise AssertionError("Main B1/B2 methods invalid")
        svm_seed = [row for row in per_seed if row["model"] == "svm"]
        rf_seed = [row for row in per_seed if row["model"] == "rf"]
        if main["svm"]["macro_f1_seed_sd"] != "" or main["svm"]["deterministic_once"].lower() != "true":
            raise AssertionError("Deterministic SVM must not have artificial seed SD")
        for key in ["macro_f1", "accuracy", "segmental_f1_at_25", "segmental_f1_at_50", "edit_score"]:
            if not close(main["svm"][f"{key}_mean"], svm_seed[0][key]):
                raise AssertionError(f"SVM main mismatch: {key}")
            values = [float(row[key]) for row in rf_seed]
            if not close(main["rf"][f"{key}_mean"], np.mean(values)) or not close(main["rf"][f"{key}_seed_sd"], np.std(values, ddof=1)):
                raise AssertionError(f"RF main mean/SD mismatch: {key}")
        audit["checks"]["aggregation"] = {"subject_equal": True, "svm_no_fake_sd": True, "rf_three_seed_sd": True}

        comparison = read_csv(results / "six_method_comparison.csv")
        expected_methods = ["B1_RBF_SVM", "B2_RANDOM_FOREST", "B3_CNN_LSTM", "E0", "E1", "E2"]
        if [row["method"] for row in comparison] != expected_methods:
            raise AssertionError("Six-method table order/content invalid")
        if [row["group"] for row in comparison[:3]] != ["external_baseline"] * 3:
            raise AssertionError("External method grouping invalid")
        selection = read_csv(results / "selection_frequency.csv")
        totals = {
            model: sum(int(row["outer_runs_selected"]) for row in selection if row["model"] == model)
            for model in ["svm", "rf"]
        }
        if totals != {"svm": 4, "rf": 12}:
            raise AssertionError("Selection frequencies invalid")
        paired = read_csv(results / "paired_with_e0_e2.csv")
        if len(paired) != 32 or {row["baseline"] for row in paired} != {"E0", "E2"}:
            raise AssertionError("Paired table invalid")
        summary = json.loads((results / "summary.json").read_text())
        if summary["formal_runs"] != 16 or summary["svm_deterministic_outer_runs"] != 4 or summary["rf_outer_runs"] != 12:
            raise AssertionError("Summary run counts invalid")
        if "SVM decision scores are uncalibrated and are not probabilities." not in summary["cautions"]:
            raise AssertionError("Uncalibrated SVM caution missing")
        audit["checks"]["paper_tables"] = {"six_methods": expected_methods, "paired_rows": 32, "selection_totals": totals}
        audit["status"] = "passed"
        dump(results / "aggregate_audit.json", audit)
        (results / "AGGREGATE_AUDIT_PASSED").write_text("B1/B2 aggregate audit passed\n")
        print(json.dumps({"status": "passed", "results": str(results), "svm_macro_f1": float(main["svm"]["macro_f1_mean"]), "rf_macro_f1": float(main["rf"]["macro_f1_mean"])}, ensure_ascii=False))
        return 0
    except Exception as exc:
        audit["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        dump(results / "aggregate_audit.json", audit)
        print(json.dumps(audit["failure"], ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
