#!/usr/bin/env python3
"""Train one outer fold of B1 RBF-SVM or B2 Random Forest on frozen features."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sklearn_common as shared  # noqa: E402

common = shared.common
SVM_CANDIDATES = [
    {"C": 0.1, "gamma_multiplier_over_dimension": 0.1},
    {"C": 0.1, "gamma_multiplier_over_dimension": 1.0},
    {"C": 1.0, "gamma_multiplier_over_dimension": 0.1},
    {"C": 1.0, "gamma_multiplier_over_dimension": 1.0},
    {"C": 10.0, "gamma_multiplier_over_dimension": 0.1},
    {"C": 10.0, "gamma_multiplier_over_dimension": 1.0},
]
RF_CANDIDATES = [
    {"max_depth": 8, "min_samples_leaf": 5},
    {"max_depth": 8, "min_samples_leaf": 1},
    {"max_depth": 16, "min_samples_leaf": 5},
    {"max_depth": 16, "min_samples_leaf": 1},
    {"max_depth": None, "min_samples_leaf": 5},
    {"max_depth": None, "min_samples_leaf": 1},
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def emit(value: dict, error: bool = False) -> None:
    """Progress logging must never turn a completed fit into a failed fit."""
    global sys
    stream = sys.stderr if error else sys.stdout
    try:
        print(json.dumps(value, ensure_ascii=False), file=stream, flush=True)
    except BrokenPipeError:
        replacement = open(os.devnull, "w")
        if error:
            sys.stderr = replacement
        else:
            sys.stdout = replacement


def build_estimator(model_name: str, candidate: dict, seed: int, class_weight: dict[int, float]):
    if model_name == "svm":
        return SVC(
            C=float(candidate["C"]),
            kernel="rbf",
            gamma=float(candidate["gamma_multiplier_over_dimension"]) / 152.0,
            class_weight=class_weight,
            probability=False,
            decision_function_shape="ovr",
            break_ties=True,
            cache_size=2048,
            shrinking=True,
            tol=1e-3,
            max_iter=-1,
        )
    return RandomForestClassifier(
        n_estimators=300,
        criterion="gini",
        max_depth=candidate["max_depth"],
        min_samples_leaf=int(candidate["min_samples_leaf"]),
        max_features="sqrt",
        bootstrap=True,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=4,
    )


def fit_scaler(model_name: str, features: np.ndarray):
    if model_name == "svm":
        scaler = StandardScaler(copy=True)
        transformed = scaler.fit_transform(features).astype(np.float32, copy=False)
        return scaler, transformed
    return None, features


def transform(scaler, features: np.ndarray) -> np.ndarray:
    return scaler.transform(features).astype(np.float32, copy=False) if scaler is not None else features


def score_estimator(model_name: str, estimator, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    predictions = estimator.predict(features).astype(np.int64)
    if model_name == "svm":
        scores = estimator.decision_function(features).astype(np.float32)
        return predictions, scores, "uncalibrated_ovr_decision_score"
    scores = estimator.predict_proba(features).astype(np.float32)
    return predictions, scores, "class_probability"


def estimator_summary(model_name: str, estimator) -> dict:
    if model_name == "svm":
        result = {
            "support_vectors": int(estimator.support_vectors_.shape[0]),
            "support_vectors_by_class": estimator.n_support_.astype(int).tolist(),
            "fit_status": int(estimator.fit_status_),
            "iterations_by_binary_problem": None,
            "iterations_field_available": hasattr(estimator, "n_iter_"),
        }
        if hasattr(estimator, "n_iter_"):
            result["iterations_by_binary_problem"] = estimator.n_iter_.astype(int).tolist()
        return result
    node_counts = [tree.tree_.node_count for tree in estimator.estimators_]
    depths = [tree.tree_.max_depth for tree in estimator.estimators_]
    return {
        "trees": len(estimator.estimators_),
        "total_nodes": int(sum(node_counts)),
        "mean_nodes": float(np.mean(node_counts)),
        "max_depth_observed": int(max(depths)),
        "mean_depth": float(np.mean(depths)),
    }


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


def checkpoint_payload(model_name: str, estimator, scaler, metadata: dict, cache_manifest: dict) -> dict:
    return {
        "checkpoint_version": "sklearn-handcrafted-v1-20260916",
        "model_name": model_name,
        "estimator": estimator,
        "scaler": scaler,
        "metadata": metadata,
        "feature_names": cache_manifest["feature_names"],
        "feature_cache_manifest_sha256": shared.sha256(shared.CACHE / "manifest.json"),
        "protocol_sha256": shared.sha256(shared.PROTOCOL),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["svm", "rf"])
    parser.add_argument("--test-person", required=True, choices=common.INCLUDED)
    parser.add_argument("--seed", required=True, type=int, choices=[42, 43, 44])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume-inner-from", type=Path)
    args = parser.parse_args()
    if args.model == "svm" and args.seed != 42:
        raise SystemExit("The deterministic SVM protocol runs once with the recorded seed 42")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for relative in ["checkpoints", "predictions", "figures/data", "artifacts"]:
        (out / relative).mkdir(parents=True, exist_ok=True)
    (out / "command.txt").write_text(" ".join(sys.argv) + "\n")
    started = time.time()
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        seed_everything(args.seed)
        protocol_text = shared.PROTOCOL.read_text(encoding="utf-8")
        if "status: frozen_before_results" not in protocol_text or "july_used: false" not in protocol_text:
            raise AssertionError("Frozen sklearn protocol invalid")
        shutil.copy2(shared.PROTOCOL, out / "config.yaml")
        environment = shared.capture_environment(out)
        source_hashes = shared.copy_sources(out, [Path(__file__).resolve()])
        cache_manifest = shared.validate_cache()
        manifest = common.manifest()
        rows_by_name = {row["athlete_id"]: row for row in manifest["sessions"]}
        train_people = [name for name in common.INCLUDED if name != args.test_person]
        # The outer test person's cache is not opened until inner selection is finished.
        train_data = {name: shared.load_features(rows_by_name[name], "train", cache_manifest) for name in train_people}
        eval_data = {name: shared.load_features(rows_by_name[name], "eval", cache_manifest) for name in train_people}
        split_data = {}
        for validation_person in train_people:
            inner_train_people = [name for name in train_people if name != validation_person]
            x_train, y_train = shared.flatten_people(inner_train_people, train_data)
            x_validation, y_validation = shared.flatten_people([validation_person], eval_data)
            counts, weights = shared.class_counts_and_weights(y_train)
            scaler, x_train_model = fit_scaler(args.model, x_train)
            x_validation_model = transform(scaler, x_validation)
            split_data[validation_person] = {
                "inner_train_people": inner_train_people,
                "x_train": x_train_model,
                "y_train": y_train,
                "x_validation": x_validation_model,
                "y_validation": y_validation,
                "scaler": scaler,
                "class_counts": counts,
                "class_weights": weights,
            }
        candidates = SVM_CANDIDATES if args.model == "svm" else RF_CANDIDATES
        search_rows = []
        candidate_summaries = []
        resume_record = None
        if args.resume_inner_from is not None:
            resume = args.resume_inner_from.resolve()
            failure = json.loads((resume / "failure.json").read_text())
            if failure.get("type") != "BrokenPipeError" or failure.get("model") != args.model or failure.get("seed") != args.seed or failure.get("test_person") != args.test_person:
                raise AssertionError("Resume source is not the matching preserved BrokenPipe failure")
            partial_path = resume / "artifacts/inner_search_partial.json"
            partial = json.loads(partial_path.read_text())
            candidate_summaries = partial["candidates"]
            if partial.get("model") != args.model or [item["candidate_index"] for item in candidate_summaries] != list(range(len(candidate_summaries))):
                raise AssertionError("Resume candidate prefix invalid")
            if [item["candidate"] for item in candidate_summaries] != candidates[: len(candidate_summaries)]:
                raise AssertionError("Resume candidates differ from frozen grid")
            for candidate_summary in candidate_summaries:
                if len(candidate_summary["inner_results"]) != 3 or {item["validation_person"] for item in candidate_summary["inner_results"]} != set(train_people):
                    raise AssertionError("Resume inner LOSO coverage invalid")
                recalculated = float(np.mean([item["metrics"]["macro_f1"] for item in candidate_summary["inner_results"]]))
                if abs(recalculated - candidate_summary["mean_inner_macro_f1"]) > 1e-12:
                    raise AssertionError("Resume candidate mean invalid")
                for item in candidate_summary["inner_results"]:
                    search_rows.append(
                        {
                            "model": args.model, "seed": args.seed, "outer_test_person": args.test_person,
                            "candidate_index": candidate_summary["candidate_index"],
                            "candidate_json": json.dumps(candidate_summary["candidate"], ensure_ascii=False, sort_keys=True),
                            "validation_person": item["validation_person"], "train_points": item["train_points"],
                            "validation_points": item["validation_points"], "fit_seconds": item["fit_seconds"],
                            "predict_seconds": item["predict_seconds"],
                            "val_loss": "not_applicable_uncalibrated" if args.model == "svm" else "not_used_for_selection",
                            **{f"val_{key}": item["metrics"][key] for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1"]},
                        }
                    )
            resume_record = {
                "source_run": str(resume), "source_failure_type": failure["type"],
                "partial_search_sha256": shared.sha256(partial_path),
                "reused_complete_candidate_indices": [item["candidate_index"] for item in candidate_summaries],
                "reused_inner_fits": len(candidate_summaries) * 3,
                "outer_test_accessed_in_source": False,
                "protocol_sha256": shared.sha256(shared.PROTOCOL),
                "feature_cache_manifest_sha256": shared.sha256(shared.CACHE / "manifest.json"),
            }
            shared.dump_json(out / "artifacts/resume_inner_search.json", resume_record)
        for candidate_index in range(len(candidate_summaries), len(candidates)):
            candidate = candidates[candidate_index]
            inner_results = []
            for validation_person in train_people:
                split = split_data[validation_person]
                estimator = build_estimator(args.model, candidate, args.seed, split["class_weights"])
                emit({"event": "fit_start", "model": args.model, "candidate": candidate_index, "validation_person": validation_person})
                fit_started = time.time()
                estimator.fit(split["x_train"], split["y_train"])
                fit_seconds = time.time() - fit_started
                predict_started = time.time()
                predictions, scores, score_kind = score_estimator(args.model, estimator, split["x_validation"])
                predict_seconds = time.time() - predict_started
                val_metrics = common.metrics(split["y_validation"], predictions)
                item = {
                    "candidate_index": candidate_index,
                    "candidate": candidate,
                    "validation_person": validation_person,
                    "inner_train_people": split["inner_train_people"],
                    "train_points": len(split["y_train"]),
                    "validation_points": len(split["y_validation"]),
                    "class_counts": split["class_counts"].tolist(),
                    "class_weights": split["class_weights"],
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                    "score_kind": score_kind,
                    "metrics": val_metrics,
                    "estimator_summary": estimator_summary(args.model, estimator),
                }
                inner_results.append(item)
                search_rows.append(
                    {
                        "model": args.model,
                        "seed": args.seed,
                        "outer_test_person": args.test_person,
                        "candidate_index": candidate_index,
                        "candidate_json": json.dumps(candidate, ensure_ascii=False, sort_keys=True),
                        "validation_person": validation_person,
                        "train_points": len(split["y_train"]),
                        "validation_points": len(split["y_validation"]),
                        "fit_seconds": fit_seconds,
                        "predict_seconds": predict_seconds,
                        "val_loss": "not_applicable_uncalibrated" if args.model == "svm" else "not_used_for_selection",
                        **{f"val_{key}": val_metrics[key] for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1"]},
                    }
                )
                emit({"event": "fit_complete", "model": args.model, "candidate": candidate_index, "validation_person": validation_person, "fit_seconds": fit_seconds, "macro_f1": val_metrics["macro_f1"]})
                del estimator, predictions, scores
            candidate_summaries.append(
                {
                    "candidate_index": candidate_index,
                    "candidate": candidate,
                    "mean_inner_macro_f1": float(np.mean([item["metrics"]["macro_f1"] for item in inner_results])),
                    "inner_results": inner_results,
                }
            )
            shared.dump_json(out / "artifacts/inner_search_partial.json", {"model": args.model, "candidates": candidate_summaries})
        selected = max(candidate_summaries, key=lambda item: (item["mean_inner_macro_f1"], -item["candidate_index"]))
        selection = {
            "model": args.model,
            "selection_metric": "mean pointwise Macro-F1 across three inner validation people",
            "candidate_tie_policy": "earlier candidate in frozen protocol order",
            "candidates": candidate_summaries,
            "selected_candidate_index": selected["candidate_index"],
            "selected_candidate": selected["candidate"],
            "selected_mean_inner_macro_f1": selected["mean_inner_macro_f1"],
            "outer_test_accessed_during_selection": False,
        }
        shared.dump_json(out / "artifacts/inner_search.json", selection)
        write_csv(out / "search_metrics.csv", search_rows)
        emit({"event": "selection_complete", "model": args.model, "selected_candidate_index": selected["candidate_index"], "selected_candidate": selected["candidate"], "mean_inner_macro_f1": selected["mean_inner_macro_f1"]})

        best_inner = max(selected["inner_results"], key=lambda item: (item["metrics"]["macro_f1"], -common.INCLUDED.index(item["validation_person"])))
        best_split = split_data[best_inner["validation_person"]]
        best_estimator = build_estimator(args.model, selected["candidate"], args.seed, best_split["class_weights"])
        best_estimator.fit(best_split["x_train"], best_split["y_train"])
        best_predictions, _, _ = score_estimator(args.model, best_estimator, best_split["x_validation"])
        best_recomputed = common.metrics(best_split["y_validation"], best_predictions)
        if abs(best_recomputed["macro_f1"] - best_inner["metrics"]["macro_f1"]) > 1e-12:
            raise AssertionError("Selected inner refit did not reproduce its validation metric")
        best_metadata = {
            "role": "selected_candidate_best_inner_validation",
            "seed": args.seed,
            "test_person": args.test_person,
            "train_people": best_split["inner_train_people"],
            "validation_person": best_inner["validation_person"],
            "candidate_index": selected["candidate_index"],
            "candidate": selected["candidate"],
            "validation_metrics": best_recomputed,
            "class_counts": best_split["class_counts"],
            "class_weights": best_split["class_weights"],
        }
        shared.save_checkpoint(out / "checkpoints/best_val.joblib", checkpoint_payload(args.model, best_estimator, best_split["scaler"], best_metadata, cache_manifest))
        del best_estimator, best_predictions

        x_outer_train, y_outer_train = shared.flatten_people(train_people, train_data)
        outer_counts, outer_weights = shared.class_counts_and_weights(y_outer_train)
        outer_scaler, x_outer_model = fit_scaler(args.model, x_outer_train)
        final_estimator = build_estimator(args.model, selected["candidate"], args.seed, outer_weights)
        final_fit_started = time.time()
        final_estimator.fit(x_outer_model, y_outer_train)
        final_fit_seconds = time.time() - final_fit_started
        final_metadata = {
            "role": "outer_refit_last",
            "seed": args.seed,
            "test_person": args.test_person,
            "train_people": train_people,
            "validation_person": None,
            "candidate_index": selected["candidate_index"],
            "candidate": selected["candidate"],
            "selected_mean_inner_macro_f1": selected["mean_inner_macro_f1"],
            "train_points": len(y_outer_train),
            "class_counts": outer_counts,
            "class_weights": outer_weights,
            "fit_seconds": final_fit_seconds,
            "estimator_summary": estimator_summary(args.model, final_estimator),
        }
        last_path = out / "checkpoints/last.joblib"
        shared.save_checkpoint(last_path, checkpoint_payload(args.model, final_estimator, outer_scaler, final_metadata, cache_manifest))

        # The outer test cache is opened only after model selection and final refit configuration are fixed.
        test = shared.load_features(rows_by_name[args.test_person], "eval", cache_manifest)
        raw_test = common.data_for(rows_by_name[args.test_person], "eval", features=False)
        if not np.array_equal(test["y"], raw_test["y"]) or not np.array_equal(test["t"], raw_test["t"]) or not np.array_equal(test["start"], raw_test["start"]):
            raise AssertionError("Cached outer test mapping differs from frozen raw contract")
        valid = test["y"] >= 0
        x_test = test["x"][valid]
        y_test = test["y"][valid]
        x_test_model = transform(outer_scaler, x_test)
        inference_started = time.time()
        flat_predictions, flat_scores, score_kind = score_estimator(args.model, final_estimator, x_test_model)
        inference_seconds = time.time() - inference_started
        predictions = np.full(test["y"].shape, -100, dtype=np.int64)
        predictions[valid] = flat_predictions
        score_grid = np.full((*test["y"].shape, 4), np.nan, dtype=np.float32)
        score_grid[valid] = flat_scores
        test_metrics = common.metrics(test["y"], predictions)
        sample_ids = np.stack([np.arange(int(start), int(start) + 400, dtype=np.int64) for start in test["start"]])
        npz_payload = {
            "labels": test["y"],
            "predictions": predictions,
            "timestamp_ms": test["t"],
            "start": test["start"],
            "sample_ids": sample_ids,
            "athlete_id": np.array(args.test_person),
            "score_kind": np.array(score_kind),
        }
        if args.model == "svm":
            npz_payload["decision_scores"] = score_grid
        else:
            npz_payload["probabilities"] = score_grid
        np.savez_compressed(out / "predictions/test_predictions.npz", **npz_payload)
        prediction_rows = []
        for window_index, time_index in zip(*np.nonzero(valid)):
            row = {
                "run_id": out.name,
                "split": "outer_test",
                "athlete_id": args.test_person,
                "window_index": int(window_index),
                "time_index": int(time_index),
                "sample_id": int(sample_ids[window_index, time_index]),
                "timestamp_ms": float(test["t"][window_index, time_index]),
                "ground_truth": int(test["y"][window_index, time_index]),
                "prediction": int(predictions[window_index, time_index]),
                "score_kind": score_kind,
                "checkpoint": str(last_path),
            }
            prefix = "decision" if args.model == "svm" else "probability"
            row.update({f"{prefix}_{name}": float(score_grid[window_index, time_index, index]) for index, name in enumerate(common.NAMES)})
            prediction_rows.append(row)
        write_csv(out / "predictions/test_predictions.csv", prediction_rows)
        np.savez_compressed(
            out / "artifacts/test_embeddings.npz",
            embeddings=x_test.astype(np.float32),
            labels=y_test,
            predictions=flat_predictions,
            sample_ids=sample_ids[valid],
            timestamps_ms=test["t"][valid],
            feature_names=np.asarray(cache_manifest["feature_names"]),
        )
        np.savez_compressed(out / "figures/data/confusion_matrix.npz", confusion_matrix=np.asarray(test_metrics["confusion_matrix"]), class_names=np.asarray(common.NAMES))
        shared.dump_json(out / "figures/data/per_class_metrics.json", test_metrics["per_class"])

        reloaded = shared.load_checkpoint(last_path)
        reload_features = transform(reloaded["scaler"], x_test)
        reload_predictions, reload_scores, _ = score_estimator(args.model, reloaded["estimator"], reload_features)
        if not np.array_equal(flat_predictions, reload_predictions) or not np.array_equal(flat_scores, reload_scores):
            raise AssertionError("Final estimator checkpoint roundtrip is not exact")
        elapsed = time.time() - started
        metrics_record = {
            "run_id": out.name,
            "status": "complete",
            "experiment": "B1_RBF_SVM" if args.model == "svm" else "B2_RANDOM_FOREST",
            "model": args.model,
            "dataset": "kayak_phase_v2_four_20260912",
            "protocol_version": "sklearn-handcrafted-four-nested-loso-v1-20260916",
            "seed": args.seed,
            "deterministic_no_seed_repeat": args.model == "svm",
            "test_person": args.test_person,
            "test_athlete": args.test_person,
            "train_people": train_people,
            "selected_candidate_index": selected["candidate_index"],
            "selected_candidate": selected["candidate"],
            "selected_mean_inner_macro_f1": selected["mean_inner_macro_f1"],
            "outer_train_points_with_overlap": len(y_outer_train),
            "evaluation_support": int(valid.sum()),
            "score_kind": score_kind,
            "metrics": test_metrics,
            **{key: test_metrics[key] for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1", "support"]},
            "final_estimator_summary": estimator_summary(args.model, final_estimator),
            "final_fit_seconds": final_fit_seconds,
            "test_inference_seconds": inference_seconds,
            "elapsed_seconds": elapsed,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "july_used": False,
            "outer_test_accessed_during_selection": False,
            "checkpoint_roundtrip_exact": True,
            "feature_cache_manifest_sha256": shared.sha256(shared.CACHE / "manifest.json"),
            "manifest_sha256": common.sha(common.MANIFEST),
            "protocol_sha256": shared.sha256(shared.PROTOCOL),
            "device": environment,
            "source_hashes": source_hashes,
            "resume_inner_search": resume_record,
        }
        shared.dump_json(out / "metrics.json", metrics_record)
        write_csv(
            out / "metrics.csv",
            [{
                "run_id": out.name, "model": args.model, "seed": args.seed, "test_person": args.test_person,
                "selected_candidate_index": selected["candidate_index"],
                "selected_candidate_json": json.dumps(selected["candidate"], sort_keys=True),
                "selected_mean_inner_macro_f1": selected["mean_inner_macro_f1"],
                "final_fit_seconds": final_fit_seconds, "test_inference_seconds": inference_seconds,
                **{key: test_metrics[key] for key in ["accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1", "support"]},
            }],
        )
        (out / "summary.md").write_text(
            f"# {metrics_record['experiment']} run summary\n\n"
            f"- Purpose: external dense four-phase baseline with frozen handcrafted features.\n"
            f"- Dataset: kayak_phase_v2_four_20260912; July excluded.\n"
            f"- Outer test person: {args.test_person}; train people: {', '.join(train_people)}.\n"
            f"- Seed: {args.seed}; device: CPU (explicit user-authorized exception).\n"
            f"- Selected candidate: `{json.dumps(selected['candidate'], ensure_ascii=False, sort_keys=True)}`.\n"
            f"- Best inner mean Macro-F1: {selected['mean_inner_macro_f1']:.9f}.\n"
            f"- Final test Macro-F1: {test_metrics['macro_f1']:.9f}; Accuracy: {test_metrics['accuracy']:.9f}.\n"
            f"- Final checkpoint: `{last_path}`.\n"
            f"- Recovery: {json.dumps(resume_record, ensure_ascii=False) if resume_record else 'none'}; checkpoint roundtrip exact.\n"
            f"- Interpretation: complete-method external baseline; not capacity matched to E0/E2/B3.\n",
            encoding="utf-8",
        )
        (out / "memory_end.txt").write_text(shared.command_text(["free", "-h"]) + "\n")
        emit({"status": "complete", "run_id": out.name, "model": args.model, "macro_f1": test_metrics["macro_f1"], "accuracy": test_metrics["accuracy"]})
        return 0
    except Exception as exc:
        failure = {
            "status": "failed",
            "run_id": out.name,
            "model": args.model,
            "seed": args.seed,
            "test_person": args.test_person,
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.time() - started,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        shared.dump_json(out / "failure.json", failure)
        (out / "summary.md").write_text(f"# Failed sklearn baseline run\n\n```json\n{json.dumps(failure, ensure_ascii=False, indent=2)}\n```\n")
        emit(failure, error=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
