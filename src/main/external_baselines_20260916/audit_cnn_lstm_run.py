#!/usr/bin/env python3
"""Independent artifact and metric audit for one formal B3 CNN-LSTM run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
COMMON_DIR = ROOT / "src/main/common_four_deterministic"
sys.path.insert(0, str(COMMON_DIR))
import common_four as common  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def close(a: float, b: float, tolerance: float = 1e-10) -> bool:
    return abs(float(a) - float(b)) <= tolerance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    artifact_dir = run / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    result = {"status": "failed", "run_id": run.name, "checks": {}}
    try:
        required = [
            "config.yaml",
            "command.txt",
            "environment.json",
            "pip_freeze.txt",
            "git_status.txt",
            "git_commit.txt",
            "train.log",
            "metrics.json",
            "metrics.csv",
            "training_curve.csv",
            "summary.txt",
            "checkpoints/best_val.pt",
            "checkpoints/last.pt",
            "predictions/test_predictions.npz",
            "predictions/test_predictions.csv",
            "artifacts/data_checks.json",
            "artifacts/inner_search.json",
            "artifacts/source_hashes.json",
            "artifacts/test_embeddings.npz",
            "artifacts/temporal_metrics.json",
            "artifacts/temporal_metrics.csv",
            "figures/data/confusion_matrix.npz",
            "figures/data/per_class_metrics.json",
        ]
        missing = [relative for relative in required if not (run / relative).is_file()]
        if missing:
            raise AssertionError(f"Required artifacts missing: {missing}")
        result["checks"]["required_artifacts"] = {"count": len(required), "missing": []}

        config = (run / "config.yaml").read_text(encoding="utf-8")
        for fragment in ["status: frozen_before_results", "july_used: false", "precision: GPU FP32; AMP disabled; TF32 disabled"]:
            if fragment not in config:
                raise AssertionError(f"Config fragment missing: {fragment}")
        environment = json.loads((run / "environment.json").read_text())
        if not environment["cuda_available"] or environment["precision"] != "float32" or environment["amp_enabled"]:
            raise AssertionError("Run did not use required GPU FP32 mode")
        if environment["tf32_matmul"] or environment["tf32_cudnn"] or not environment["deterministic_algorithms"]:
            raise AssertionError("Determinism/TF32 contract violated")
        result["checks"]["execution"] = {
            "device": environment.get("device_name"), "precision": "float32", "amp": False, "tf32": False, "deterministic": True
        }

        metrics = json.loads((run / "metrics.json").read_text())
        if metrics["status"] != "complete" or metrics["experiment"] != "B3_CNN_LSTM" or metrics["july_used"]:
            raise AssertionError("Metrics metadata invalid")
        if metrics["seed"] not in [42, 43, 44] or metrics["test_person"] not in common.INCLUDED:
            raise AssertionError("Seed/person outside frozen protocol")
        manifest = common.manifest()
        rows = {row["athlete_id"]: row for row in manifest["sessions"]}
        expected = common.data_for(rows[metrics["test_person"]], "eval", features=False)
        prediction_path = run / "predictions/test_predictions.npz"
        with np.load(prediction_path) as saved:
            labels = saved["labels"]
            predictions = saved["predictions"]
            probabilities = saved["probabilities"]
            timestamps = saved["timestamp_ms"]
            starts = saved["start"] if "start" in saved.files else saved["window_start"]
            sample_ids = saved["sample_ids"]
            aliases_equal = (
                np.array_equal(labels, saved["y_true"])
                and np.array_equal(predictions, saved["y_pred"])
                and np.array_equal(timestamps, saved["timestamps_ms"])
            )
        if not aliases_equal:
            raise AssertionError("Prediction aliases differ")
        if not np.array_equal(labels, expected["y"]) or not np.array_equal(timestamps, expected["t"]) or not np.array_equal(starts, expected["start"]):
            raise AssertionError("Predictions do not follow frozen evaluation data contract")
        expected_ids = np.stack([np.arange(int(start), int(start) + 400) for start in expected["start"]])
        if not np.array_equal(sample_ids, expected_ids):
            raise AssertionError("Sample identifiers invalid")
        if probabilities.shape != (*labels.shape, 4) or predictions.shape != labels.shape:
            raise AssertionError("Prediction shape invalid")
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=-1), 1.0, atol=2e-6):
            raise AssertionError("Probabilities invalid")
        if not np.array_equal(predictions, probabilities.argmax(axis=-1)):
            raise AssertionError("Predictions are not probability argmax")
        recomputed = common.metrics(labels, predictions)
        for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1"]:
            if not close(recomputed[key], metrics[key]):
                raise AssertionError(f"Metric mismatch: {key}")
        if recomputed["support"] != metrics["support"] or recomputed["confusion_matrix"] != metrics["metrics"]["confusion_matrix"]:
            raise AssertionError("Support or confusion matrix mismatch")
        result["checks"]["predictions_and_metrics"] = {
            "sha256": sha256(prediction_path), "support": recomputed["support"], "macro_f1": recomputed["macro_f1"]
        }

        search = json.loads((artifact_dir / "inner_search.json").read_text())
        candidates = search["candidates"]
        expected_grid = [(64, 3e-4), (64, 1e-3), (64, 3e-3), (128, 3e-4), (128, 1e-3), (128, 3e-3)]
        actual_grid = [(row["hidden_size"], row["learning_rate"]) for row in candidates]
        if actual_grid != expected_grid or [row["candidate_index"] for row in candidates] != list(range(6)):
            raise AssertionError("Inner candidate grid/order changed")
        checkpoint_hashes = {}
        for candidate in candidates:
            inner = candidate["inner_results"]
            if len(inner) != 3 or {row["validation_person"] for row in inner} != set(metrics["train_people"]):
                raise AssertionError("Inner LOSO coverage invalid")
            recalculated_mean = float(np.mean([row["best_macro_f1"] for row in inner]))
            if not close(recalculated_mean, candidate["mean_inner_macro_f1"]):
                raise AssertionError("Candidate mean invalid")
            for row in inner:
                path = Path(row["checkpoint"])
                if path.parent != run / "checkpoints" or not path.is_file() or sha256(path) != row["checkpoint_sha256"]:
                    raise AssertionError(f"Inner checkpoint invalid: {path}")
                checkpoint_hashes[path.name] = row["checkpoint_sha256"]
        if len(checkpoint_hashes) != 18:
            raise AssertionError(f"Expected 18 inner checkpoints, found {len(checkpoint_hashes)}")
        selected = max(candidates, key=lambda row: (row["mean_inner_macro_f1"], -row["candidate_index"]))
        if selected["candidate_index"] != search["selected_candidate_index"]:
            raise AssertionError("Selected candidate is not the frozen deterministic argmax")
        expected_refit = max(1, int(math.floor(float(np.median(selected["inner_best_epochs"])) + 0.5)))
        if expected_refit != search["outer_refit_epochs"] or expected_refit != metrics["outer_refit_epochs"]:
            raise AssertionError("Outer refit epoch rule invalid")
        result["checks"]["nested_selection"] = {
            "candidates": 6, "inner_fits": 18, "selected_candidate": selected["candidate_index"], "refit_epochs": expected_refit
        }

        with (run / "training_curve.csv").open(encoding="utf-8-sig") as handle:
            history = list(csv.DictReader(handle))
        inner_history = [row for row in history if row["stage"] == "inner"]
        if not inner_history or any(row["val_loss"] == "" or not np.isfinite(float(row["val_loss"])) for row in inner_history):
            raise AssertionError("Actual numeric validation loss is missing")
        covered = {(int(row["candidate_index"]), row["inner_validation_person"]) for row in inner_history}
        expected_covered = {(i, person) for i in range(6) for person in metrics["train_people"]}
        if covered != expected_covered:
            raise AssertionError("Training history does not cover every inner fit")
        result["checks"]["history"] = {"rows": len(history), "inner_rows": len(inner_history), "all_val_losses_numeric": True}

        last = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
        checkpoint_keys = {
            "model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "epoch", "global_step", "seed",
            "architecture", "training", "normalization", "class_counts", "class_weights", "train_people", "rng_state",
        }
        if not checkpoint_keys.issubset(last) or last["training"]["role"] != "outer_refit_last":
            raise AssertionError("Last checkpoint is not resumable/complete")
        if last["epoch"] != metrics["outer_refit_epochs"] or last["architecture"]["hidden_size"] != metrics["selected_hidden_size"]:
            raise AssertionError("Checkpoint differs from selected model")
        result["checks"]["checkpoint"] = {"sha256": sha256(run / "checkpoints/last.pt"), "required_state": "passed"}

        with np.load(artifact_dir / "test_embeddings.npz") as embedded:
            embeddings = embedded["embeddings"]
            embedded_labels = embedded["labels"]
            embedded_ids = embedded["sample_ids"]
        valid = labels >= 0
        if embeddings.shape != (int(valid.sum()), 400 // 400 * metrics["selected_hidden_size"]):
            raise AssertionError(f"Embedding shape invalid: {embeddings.shape}")
        if not np.array_equal(embedded_labels, labels[valid]) or not np.array_equal(embedded_ids, sample_ids[valid]):
            raise AssertionError("Embedding labels/sample IDs differ")
        temporal = json.loads((artifact_dir / "temporal_metrics.json").read_text())
        if temporal["version"] != "kayak-temporal-metrics-v2-20260914" or temporal["valid_samples"] != recomputed["support"]:
            raise AssertionError("Temporal metric protocol invalid")
        for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1"]:
            if not close(temporal["point"][key], recomputed[key]):
                raise AssertionError(f"Temporal point metric mismatch: {key}")
        result["checks"]["embeddings_and_temporal"] = {
            "embedding_shape": list(embeddings.shape),
            "f1_at_25": temporal["segmental"]["f1_at_25"]["f1"],
            "edit_score": temporal["edit_score"],
        }

        if not metrics["checkpoint_roundtrip_exact"] or not metrics["support_matches_data_contract"]:
            raise AssertionError("Roundtrip or support assertion absent")
        result["status"] = "passed"
        dump(artifact_dir / "audit.json", result)
        (artifact_dir / "AUDIT_PASSED").write_text("independent audit passed\n")
        print(json.dumps({"status": "passed", "run_id": run.name, "macro_f1": recomputed["macro_f1"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        import traceback

        result["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        dump(artifact_dir / "audit.json", result)
        print(json.dumps(result["failure"], ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
