#!/usr/bin/env python3
"""Independent artifact and metric audit for one CPU SVM/RF outer run."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sklearn_common as shared  # noqa: E402
from run_sklearn_four import RF_CANDIDATES, SVM_CANDIDATES, score_estimator, transform  # noqa: E402

common = shared.common


def close(a, b, tolerance=1e-10) -> bool:
    return abs(float(a) - float(b)) <= tolerance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    artifacts = run / "artifacts"
    artifacts.mkdir(exist_ok=True)
    audit = {"status": "failed", "run_id": run.name, "checks": {}}
    try:
        required = [
            "config.yaml", "command.txt", "git_commit.txt", "git_status.txt", "environment.json", "environment.txt",
            "pip_freeze.txt", "train.log", "metrics.json", "metrics.csv", "search_metrics.csv", "summary.md",
            "checkpoints/best_val.joblib", "checkpoints/last.joblib", "predictions/test_predictions.npz",
            "predictions/test_predictions.csv", "artifacts/inner_search.json", "artifacts/source_hashes.json",
            "artifacts/test_embeddings.npz", "artifacts/temporal_metrics.json", "artifacts/temporal_metrics.csv",
            "figures/data/confusion_matrix.npz", "figures/data/per_class_metrics.json",
        ]
        missing = [name for name in required if not (run / name).is_file()]
        if missing:
            raise AssertionError(f"Required artifacts missing: {missing}")
        metrics = json.loads((run / "metrics.json").read_text())
        model_name = metrics["model"]
        if model_name not in ["svm", "rf"] or metrics["status"] != "complete" or metrics["july_used"]:
            raise AssertionError("Run metadata invalid")
        if metrics["protocol_version"] != "sklearn-handcrafted-four-nested-loso-v1-20260916":
            raise AssertionError("Protocol version invalid")
        if metrics["device"]["device"] != "cpu" or metrics["device"]["cuda_visible_devices"] not in ["", None]:
            raise AssertionError("CPU exception execution record invalid")
        if model_name == "svm" and (metrics["seed"] != 42 or not metrics["deterministic_no_seed_repeat"]):
            raise AssertionError("SVM repeat policy invalid")
        if model_name == "rf" and metrics["seed"] not in [42, 43, 44]:
            raise AssertionError("RF seed invalid")
        audit["checks"]["metadata"] = {"model": model_name, "seed": metrics["seed"], "device": "cpu", "july_used": False}

        search = json.loads((artifacts / "inner_search.json").read_text())
        candidates = search["candidates"]
        expected_candidates = SVM_CANDIDATES if model_name == "svm" else RF_CANDIDATES
        actual_candidates = [row["candidate"] for row in candidates]
        if actual_candidates != expected_candidates or [row["candidate_index"] for row in candidates] != list(range(6)):
            raise AssertionError("Candidate order/grid changed")
        for candidate in candidates:
            inner = candidate["inner_results"]
            if len(inner) != 3 or {item["validation_person"] for item in inner} != set(metrics["train_people"]):
                raise AssertionError("Inner LOSO coverage invalid")
            calculated = float(np.mean([item["metrics"]["macro_f1"] for item in inner]))
            if not close(calculated, candidate["mean_inner_macro_f1"]):
                raise AssertionError("Inner candidate mean invalid")
        selected = max(candidates, key=lambda item: (item["mean_inner_macro_f1"], -item["candidate_index"]))
        if selected["candidate_index"] != search["selected_candidate_index"] or selected["candidate"] != metrics["selected_candidate"]:
            raise AssertionError("Deterministic inner selection invalid")
        with (run / "search_metrics.csv").open(encoding="utf-8-sig") as handle:
            search_rows = list(csv.DictReader(handle))
        if len(search_rows) != 18:
            raise AssertionError(f"Expected 18 inner fit rows, found {len(search_rows)}")
        coverage = {(int(row["candidate_index"]), row["validation_person"]) for row in search_rows}
        if coverage != {(index, person) for index in range(6) for person in metrics["train_people"]}:
            raise AssertionError("Search CSV coverage invalid")
        if any(not np.isfinite(float(row["fit_seconds"])) or float(row["fit_seconds"]) <= 0 for row in search_rows):
            raise AssertionError("Search fit timing invalid")
        audit["checks"]["nested_selection"] = {"candidates": 6, "inner_fits": 18, "selected_candidate": selected["candidate_index"]}

        cache = shared.validate_cache()
        manifest = common.manifest()
        rows = {row["athlete_id"]: row for row in manifest["sessions"]}
        expected = shared.load_features(rows[metrics["test_person"]], "eval", cache)
        with np.load(run / "predictions/test_predictions.npz") as saved:
            labels = saved["labels"]
            predictions = saved["predictions"]
            timestamps = saved["timestamp_ms"]
            starts = saved["start"]
            sample_ids = saved["sample_ids"]
            score_kind = str(saved["score_kind"].item())
            scores = saved["decision_scores"] if model_name == "svm" else saved["probabilities"]
            if model_name == "svm" and "probabilities" in saved.files:
                raise AssertionError("Uncalibrated SVM scores were mislabeled as probabilities")
        if not np.array_equal(labels, expected["y"]) or not np.array_equal(timestamps, expected["t"]) or not np.array_equal(starts, expected["start"]):
            raise AssertionError("Outer predictions differ from frozen test support")
        expected_ids = np.stack([np.arange(int(start), int(start) + 400) for start in starts])
        if not np.array_equal(sample_ids, expected_ids):
            raise AssertionError("Sample IDs invalid")
        valid = labels >= 0
        if not np.isfinite(scores[valid]).all() or not np.isnan(scores[~valid]).all():
            raise AssertionError("Saved score mask or finiteness invalid")
        if model_name == "rf":
            if score_kind != "class_probability" or not np.allclose(scores[valid].sum(axis=-1), 1.0, atol=2e-6):
                raise AssertionError("RF probabilities invalid")
        else:
            if score_kind != "uncalibrated_ovr_decision_score":
                raise AssertionError("SVM decision-score label invalid")
        recomputed = common.metrics(labels, predictions)
        for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1"]:
            if not close(recomputed[key], metrics[key]):
                raise AssertionError(f"Metric mismatch: {key}")
        if recomputed["support"] != metrics["support"] or recomputed["confusion_matrix"] != metrics["metrics"]["confusion_matrix"]:
            raise AssertionError("Support/confusion matrix mismatch")
        audit["checks"]["predictions"] = {"support": recomputed["support"], "macro_f1": recomputed["macro_f1"], "score_kind": score_kind}

        last = shared.load_checkpoint(run / "checkpoints/last.joblib")
        best = shared.load_checkpoint(run / "checkpoints/best_val.joblib")
        required_checkpoint = {"checkpoint_version", "model_name", "estimator", "scaler", "metadata", "feature_names", "feature_cache_manifest_sha256", "protocol_sha256"}
        if not required_checkpoint.issubset(last) or not required_checkpoint.issubset(best):
            raise AssertionError("Checkpoint payload incomplete")
        if last["metadata"]["role"] != "outer_refit_last" or best["metadata"]["role"] != "selected_candidate_best_inner_validation":
            raise AssertionError("Checkpoint roles invalid")
        if len(last["feature_names"]) != 152 or last["feature_cache_manifest_sha256"] != metrics["feature_cache_manifest_sha256"]:
            raise AssertionError("Checkpoint feature contract invalid")
        x_valid = expected["x"][valid]
        reload_predictions, reload_scores, reload_kind = score_estimator(model_name, last["estimator"], transform(last["scaler"], x_valid))
        if not np.array_equal(reload_predictions, predictions[valid]) or not np.array_equal(reload_scores, scores[valid]) or reload_kind != score_kind:
            raise AssertionError("Independent checkpoint reload differs from saved predictions")
        audit["checks"]["checkpoints"] = {
            "last_sha256": shared.sha256(run / "checkpoints/last.joblib"),
            "best_val_sha256": shared.sha256(run / "checkpoints/best_val.joblib"),
            "roundtrip_exact": True,
        }

        with np.load(artifacts / "test_embeddings.npz") as embedded:
            embeddings = embedded["embeddings"]
            embedding_labels = embedded["labels"]
            embedding_ids = embedded["sample_ids"]
            feature_names = embedded["feature_names"]
        if embeddings.shape != (int(valid.sum()), 152) or len(feature_names) != 152:
            raise AssertionError("Handcrafted test embedding shape invalid")
        if not np.array_equal(embedding_labels, labels[valid]) or not np.array_equal(embedding_ids, sample_ids[valid]):
            raise AssertionError("Embedding mapping invalid")
        temporal = json.loads((artifacts / "temporal_metrics.json").read_text())
        if temporal["version"] != "kayak-temporal-metrics-v2-20260914" or temporal["valid_samples"] != recomputed["support"]:
            raise AssertionError("Temporal metric protocol/support invalid")
        for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1"]:
            if not close(temporal["point"][key], recomputed[key]):
                raise AssertionError(f"Temporal point metric mismatch: {key}")
        audit["checks"]["features_and_temporal"] = {
            "feature_shape": list(embeddings.shape), "f1_at_25": temporal["segmental"]["f1_at_25"]["f1"], "edit": temporal["edit_score"]
        }
        if not metrics["checkpoint_roundtrip_exact"] or metrics["outer_test_accessed_during_selection"]:
            raise AssertionError("Selection isolation or roundtrip flag invalid")
        audit["status"] = "passed"
        shared.dump_json(artifacts / "audit.json", audit)
        (artifacts / "AUDIT_PASSED").write_text("independent sklearn baseline audit passed\n")
        print(json.dumps({"status": "passed", "run_id": run.name, "model": model_name, "macro_f1": recomputed["macro_f1"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        audit["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        shared.dump_json(artifacts / "audit.json", audit)
        print(json.dumps(audit["failure"], ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
