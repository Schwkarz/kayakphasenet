#!/usr/bin/env python3
"""Leakage, cache, runtime and full-inner-fit preflight for CPU B1/B2."""
from __future__ import annotations

import argparse
import csv
import json
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sklearn_common as shared  # noqa: E402
from handcrafted_features import self_test  # noqa: E402
from run_sklearn_four import build_estimator, fit_scaler, score_estimator, transform  # noqa: E402

common = shared.common
PRIMARY_RESULTS = ROOT / "paper/results/20260914_four_gold_primary_v3_microf1/per_run_results.csv"


def timing_child(model_name: str, output: Path) -> int:
    try:
        cache = shared.validate_cache()
        manifest = common.manifest()
        rows = {row["athlete_id"]: row for row in manifest["sessions"]}
        train_data = {name: shared.load_features(rows[name], "train", cache) for name in ["乙", "丙"]}
        validation_data = {"丁": shared.load_features(rows["丁"], "eval", cache)}
        x_train, y_train = shared.flatten_people(["乙", "丙"], train_data)
        x_validation, y_validation = shared.flatten_people(["丁"], validation_data)
        counts, weights = shared.class_counts_and_weights(y_train)
        scaler, x_train_model = fit_scaler(model_name, x_train)
        x_validation_model = transform(scaler, x_validation)
        candidate = (
            {"C": 10.0, "gamma_multiplier_over_dimension": 1.0}
            if model_name == "svm"
            else {"max_depth": None, "min_samples_leaf": 1}
        )
        estimator = build_estimator(model_name, candidate, 42, weights)
        started = time.time()
        estimator.fit(x_train_model, y_train)
        fit_seconds = time.time() - started
        predictions, scores, score_kind = score_estimator(model_name, estimator, x_validation_model)
        metrics = common.metrics(y_validation, predictions)
        record = {
            "status": "passed",
            "model": model_name,
            "candidate": candidate,
            "train_people": ["乙", "丙"],
            "validation_person": "丁",
            "train_points": len(y_train),
            "validation_points": len(y_validation),
            "class_counts": counts.tolist(),
            "fit_seconds": fit_seconds,
            "macro_f1": metrics["macro_f1"],
            "score_kind": score_kind,
            "score_shape": list(scores.shape),
            "finite_scores": bool(np.isfinite(scores).all()),
            "repeat_predict_exact": bool(np.array_equal(predictions, estimator.predict(x_validation_model))),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        shared.dump_json(output, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        failure = {"status": "failed", "model": model_name, "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        shared.dump_json(output, failure)
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--child-model", choices=["svm", "rf"])
    args = parser.parse_args()
    if args.child_model:
        return timing_child(args.child_model, args.output.resolve())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    record = {"status": "failed", "checks": {}}
    try:
        protocol = shared.PROTOCOL.read_text(encoding="utf-8")
        required = [
            "status: frozen_before_results", "dimension: 152", "july_used: false",
            "CPU exception explicitly authorized by user on 2026-09-16",
            "hardest full inner fit must complete within 600 seconds",
        ]
        missing = [item for item in required if item not in protocol]
        if missing:
            raise AssertionError(f"Protocol fragments missing: {missing}")
        record["checks"]["protocol"] = {"sha256": shared.sha256(shared.PROTOCOL), "fragments": "passed"}
        record["checks"]["feature_self_test"] = self_test()
        cache = shared.validate_cache()
        record["checks"]["cache"] = {
            "path": str(shared.CACHE), "manifest_sha256": shared.sha256(shared.CACHE / "manifest.json"),
            "files": len(cache["files"]), "repeatability": cache["repeatability"], "july_used": cache["july_used"],
        }
        manifest = common.manifest()
        rows = {row["athlete_id"]: row for row in manifest["sessions"]}
        with PRIMARY_RESULTS.open(encoding="utf-8-sig") as handle:
            primary = list(csv.DictReader(handle))
        data_contract = {}
        for person in common.INCLUDED:
            cached = shared.load_features(rows[person], "eval", cache)
            reference_row = [row for row in primary if row["experiment"] == "E0" and row["seed"] == "42" and row["test_athlete"] == person]
            if len(reference_row) != 1:
                raise AssertionError(f"Missing unique E0 reference for {person}")
            reference_path = ROOT / "runs" / reference_row[0]["run_id"] / "predictions/test_predictions.npz"
            with np.load(reference_path) as reference:
                exact = (
                    np.array_equal(cached["y"], reference["labels"])
                    and np.array_equal(cached["t"], reference["timestamp_ms"])
                    and np.array_equal(cached["start"], reference["start"])
                )
            if not exact:
                raise AssertionError(f"Cached evaluation contract differs from E0 for {person}")
            data_contract[person] = {
                "shape": list(cached["x"].shape), "support": int((cached["y"] >= 0).sum()),
                "reference_run": reference_row[0]["run_id"], "mapping_exact": True,
            }
        record["checks"]["data_contract"] = data_contract
        # Full dense-point inner fits, including the predeclared hardest candidates.
        for model_name in ["svm", "rf"]:
            child_output = out / f"{model_name}_full_inner_timing.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--output", str(child_output), "--child-model", model_name]
            started = time.time()
            try:
                result = subprocess.run(command, text=True, capture_output=True, timeout=600, check=False)
            except subprocess.TimeoutExpired as exc:
                (out / f"{model_name}_full_inner_timing.log").write_text((exc.stdout or "") + (exc.stderr or ""))
                raise RuntimeError(f"{model_name} hardest full inner fit exceeded frozen 600-second stop condition")
            (out / f"{model_name}_full_inner_timing.log").write_text(result.stdout + result.stderr)
            if result.returncode != 0:
                raise RuntimeError(f"{model_name} full-inner timing child failed with exit={result.returncode}")
            child = json.loads(child_output.read_text())
            if child["status"] != "passed" or not child["finite_scores"] or not child["repeat_predict_exact"]:
                raise AssertionError(f"{model_name} timing/score preflight invalid")
            child["parent_wall_seconds"] = time.time() - started
            record["checks"][f"{model_name}_full_inner"] = child
        record["environment"] = {
            "cpu": shared.command_text(["bash", "-lc", "lscpu | sed -n '1,24p'"]),
            "memory": shared.command_text(["free", "-h"]),
            "load": shared.command_text(["uptime"]),
        }
        record["source_hashes"] = {
            str(shared.PROTOCOL): shared.sha256(shared.PROTOCOL),
            str(HERE / "handcrafted_features.py"): shared.sha256(HERE / "handcrafted_features.py"),
            str(HERE / "run_sklearn_four.py"): shared.sha256(HERE / "run_sklearn_four.py"),
            str(Path(__file__).resolve()): shared.sha256(Path(__file__).resolve()),
        }
        record["status"] = "passed"
        shared.dump_json(out / "preflight.json", record)
        (out / "PASSED").write_text("sklearn CPU baseline preflight passed\n")
        print(json.dumps({"status": "passed", "output": str(out), "svm_fit_seconds": record["checks"]["svm_full_inner"]["fit_seconds"], "rf_fit_seconds": record["checks"]["rf_full_inner"]["fit_seconds"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        record["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        shared.dump_json(out / "preflight.json", record)
        print(json.dumps(record["failure"], ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
