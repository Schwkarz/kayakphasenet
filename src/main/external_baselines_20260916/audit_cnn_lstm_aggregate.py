#!/usr/bin/env python3
"""Independent aggregate audit for the B3 CNN-LSTM paper tables."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
PEOPLE = ["甲", "乙", "丙", "丁"]
SEEDS = [42, 43, 44]
METRICS = [
    "macro_f1", "micro_f1", "balanced_accuracy", "accuracy", "segmental_f1_at_10",
    "segmental_f1_at_25", "segmental_f1_at_50", "edit_score", "boundary_f1_at_100ms",
    "boundary_f1_at_200ms", "boundary_f1_at_400ms", "illegal_transition_rate",
    "predicted_to_true_segment_ratio",
]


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
            "per_run_results.csv", "per_seed_results.csv", "per_subject_results.csv", "main_result.csv",
            "comparison_with_primary_models.csv", "paired_with_e0_e2.csv", "paired_with_e0_e2_by_seed.csv",
            "selection_frequency.csv", "source_hashes.json", "summary.json",
        ]
        missing = [name for name in required if not (results / name).is_file()]
        if missing:
            raise AssertionError(f"Missing aggregate files: {missing}")
        rows = read_csv(results / "per_run_results.csv")
        if len(rows) != 12:
            raise AssertionError(f"Expected 12 runs, found {len(rows)}")
        matrix = {(int(row["seed"]), row["test_athlete"]) for row in rows}
        expected = {(seed, person) for seed in SEEDS for person in PEOPLE}
        if matrix != expected or len({row["run_id"] for row in rows}) != 12:
            raise AssertionError("Seed/person matrix or run IDs invalid")
        for row in rows:
            run = ROOT / "runs" / row["run_id"]
            if not (run / "artifacts/AUDIT_PASSED").is_file() or not (run / "metrics.json").is_file():
                raise AssertionError(f"Source run is not independently audited: {run}")
            metrics = json.loads((run / "metrics.json").read_text())
            if not close(row["macro_f1"], metrics["macro_f1"]) or not close(row["accuracy"], metrics["accuracy"]):
                raise AssertionError(f"Source metric changed: {run.name}")
        audit["checks"]["run_matrix"] = {"runs": 12, "seeds": 3, "subjects": 4, "source_audits": "passed"}

        per_seed = read_csv(results / "per_seed_results.csv")
        if len(per_seed) != 3 or {int(row["seed"]) for row in per_seed} != set(SEEDS):
            raise AssertionError("Per-seed table invalid")
        for seed_row in per_seed:
            group = [row for row in rows if int(row["seed"]) == int(seed_row["seed"])]
            if len(group) != 4:
                raise AssertionError("Per-seed subject count invalid")
            for metric in METRICS:
                expected_mean = float(np.mean([float(row[metric]) for row in group]))
                if not close(expected_mean, seed_row[metric]):
                    raise AssertionError(f"Per-seed mean mismatch: seed={seed_row['seed']} metric={metric}")
        main_rows = read_csv(results / "main_result.csv")
        if len(main_rows) != 1:
            raise AssertionError("Main table must contain one B3 row")
        main = main_rows[0]
        for metric in METRICS:
            values = [float(row[metric]) for row in per_seed]
            avg = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            ci = 4.302652729911275 * sd / math.sqrt(3)
            for suffix, expected_value in [("mean", avg), ("seed_sd", sd), ("95ci_halfwidth_t_df2", ci)]:
                if not close(main[f"{metric}_{suffix}"], expected_value):
                    raise AssertionError(f"Main aggregation mismatch: {metric}_{suffix}")
        audit["checks"]["subject_equal_aggregation"] = {"per_seed": "passed", "main_mean_sd_ci": "passed"}

        per_subject = read_csv(results / "per_subject_results.csv")
        if len(per_subject) != 4 or {row["test_athlete"] for row in per_subject} != set(PEOPLE):
            raise AssertionError("Per-subject table invalid")
        comparison = read_csv(results / "comparison_with_primary_models.csv")
        if {row["experiment"] for row in comparison} != {"E0", "E1", "E2", "B3_CNN_LSTM"}:
            raise AssertionError("Primary comparison rows invalid")
        paired = read_csv(results / "paired_with_e0_e2.csv")
        if len(paired) != 24 or {row["baseline"] for row in paired} != {"E0", "E2"}:
            raise AssertionError("Paired comparison invalid")
        paired_seed = read_csv(results / "paired_with_e0_e2_by_seed.csv")
        if len(paired_seed) != 6:
            raise AssertionError("Paired seed summary invalid")
        selection = read_csv(results / "selection_frequency.csv")
        if sum(int(row["outer_runs_selected"]) for row in selection) != 12:
            raise AssertionError("Selection frequencies do not total 12")
        summary = json.loads((results / "summary.json").read_text())
        if summary["runs"] != 12 or summary["protocol"] != "cnn-lstm-four-nested-loso-v1-20260916":
            raise AssertionError("Summary metadata invalid")
        if "July unlabeled recordings are excluded from training, selection, and evaluation." not in summary["cautions"]:
            raise AssertionError("July exclusion missing")
        audit["checks"]["tables"] = {
            "per_subject": 4, "comparison_models": 4, "paired_rows": 24, "selection_total": 12, "july_excluded": True
        }
        audit["status"] = "passed"
        dump(results / "aggregate_audit.json", audit)
        (results / "AGGREGATE_AUDIT_PASSED").write_text("aggregate audit passed\n")
        print(json.dumps({"status": "passed", "results": str(results), "macro_f1": float(main["macro_f1_mean"])}, ensure_ascii=False))
        return 0
    except Exception as exc:
        import traceback

        audit["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        dump(results / "aggregate_audit.json", audit)
        print(json.dumps(audit["failure"], ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
