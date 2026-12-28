"""Independent audit of the already frozen logprior03 outer re-evaluation.

No model fitting, candidate selection, or parameter changes. The source auditor
is imported for independent numerical references; experimental method.py is not.
"""
from __future__ import annotations

import os
for _key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import datetime as dt
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch
import yaml

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def main():
    start_time = time.monotonic()
    A = module(Path(__file__).with_name("audit_kayakphase_temporal_decode_20261030.py"), "independent_source_audit_reference")
    exp = ROOT / "experiments/kayakphase_temporal_decode/20261030_final"
    source_exp = ROOT / "experiments/kayakphase_temporal_decode/20261030_source_only"
    protocol = yaml.safe_load((ROOT / "configs/kayakphase_temporal_decode_20261030/final_protocol.yaml").read_text())
    source_audit = A.load(source_exp / "audit.json")
    selection = A.load(source_exp / "selection.json")
    source_frozen = A.load(source_exp / "source_protocol_frozen.json")
    final_frozen_path = exp / "final_frozen_before_outer.json"
    final_frozen = A.load(final_frozen_path)
    summary = A.load(exp / "summary.json")
    access = A.load(exp / "outer_access.json")
    assert source_audit["status"] == "passed" and selection["eligible_for_outer"]
    assert source_audit["auditor_sha256"] == A.sha(Path(A.__file__))
    assert protocol["candidate"] == selection["selected_candidate"] == {"id": "logprior03", "kind": "logprior", "weight": .3}
    assert protocol["confirmation_seeds"] == [42, 43, 44]
    assert protocol["prior_people"] == ["乙", "丙", "丁"]
    assert protocol["outer_person"] == "甲" and protocol["new_trainable_parameters"] == 0
    assert final_frozen["protocol"] == protocol == summary["protocol"]
    assert final_frozen["selected_candidate"] == protocol["candidate"]
    assert final_frozen["training_updates"] == 0 and not final_frozen["current_outer_arrays_opened"]
    assert summary["status"] == "completed" and summary["no_new_training"] and summary["all_frozen_hashes_unchanged"]
    assert summary["historical_outer_seen"] and final_frozen["historical_outer_seen"] and access["historical_outer_seen"]
    assert protocol["source_selection_sha256"] == A.sha(source_exp / "selection.json")
    assert protocol["source_freeze_sha256"] == A.sha(source_exp / "source_protocol_frozen.json")
    assert final_frozen["source_audit_sha256"] == summary["source_audit_sha256"] == A.sha(source_exp / "audit.json")
    assert final_frozen["source_selection_sha256"] == summary["source_selection_sha256"] == A.sha(source_exp / "selection.json")
    assert access["freeze_sha256"] == summary["final_freeze_sha256"] == A.sha(final_frozen_path)
    freeze_time = dt.datetime.fromisoformat(final_frozen["frozen_at"])
    access_time = dt.datetime.fromisoformat(access["accessed_at"])
    assert dt.datetime.fromisoformat(source_audit["completed_at"]) <= freeze_time < access_time
    assert dt.datetime.fromisoformat(selection["selected_at"]) < freeze_time
    assert all(A.sha(p) == expected for p, expected in source_frozen["files"].items())
    assert all(A.sha(p) == expected for p, expected in final_frozen["files"].items())
    manifest = A.load(ROOT / "data/manifests/kayak_phase_v2_four_20260912/frozen_manifest.json")
    source_rows = {r["slug"]: r for r in manifest["sessions"] if r["athlete_id"] in protocol["prior_people"]}
    assert set(source_rows) == {"p02", "p03", "p04"}
    coverage = {slug: A.source_coverage(row) for slug, row in source_rows.items()}
    stats = A.reference_stats(list(coverage.values()))
    A.compare(final_frozen["all_source_statistics"], stats)
    A.compare(summary["all_source_statistics"], stats)
    assert final_frozen["all_source_statistics"]["training_people"] == protocol["prior_people"]
    # Confirm the frozen input weights belong to the previously audited, unchanged originals.
    old_exp = ROOT / "experiments/kayakphase_full_detail/20261030_final"
    old_freeze = A.load(old_exp / "all_final_models_frozen.json")
    assert A.load(old_exp / "audit.json")["status"] == "passed"
    temporal = module(ROOT / "scripts/eval/temporal_segmentation_metrics_20260913.py", "locked_temporal_final_audit")
    assert [r["seed"] for r in summary["results"]] == [42, 43, 44]
    rows, checked_rows, frozen_files = [], 0, len(final_frozen["files"])
    baseline_budgets, checkpoint_hashes = {}, {}
    for seed, result in zip(protocol["confirmation_seeds"], summary["results"]):
        run = ROOT / "runs" / (protocol["run_prefix"] + str(seed))
        input_run = ROOT / "runs" / (protocol["input_run_prefix"] + str(seed))
        inp = final_frozen["inputs"][str(seed)]
        assert inp["input_run_id"] == input_run.name and result["input_run_id"] == input_run.name
        assert result == A.load(run / "metrics.json")
        assert result["run_id"] == run.name and result["status"] == "completed"
        assert result["selected_candidate"] == protocol["candidate"]
        assert result["training_epochs"] == result["training_steps"] == 0 and result["neural_forward"] is False
        assert result["repeated_decode_exact"]
        assert result["freeze_sha256"] == A.sha(final_frozen_path)
        assert A.sha(run / "artifacts/final_frozen_before_outer.json") == A.sha(final_frozen_path)
        base_ckpt = input_run / "checkpoints/last.pt"
        assert A.sha(base_ckpt) == inp["checkpoint_sha256"] == result["base_checkpoint_sha256"]
        assert old_freeze["final_checkpoints"][str(input_run)] == inp["checkpoint_sha256"]
        assert str(base_ckpt) == result["base_checkpoint"] == inp["checkpoint"]
        assert A.sha(inp["prediction_path"]) == inp["prediction_sha256"]
        old_metrics = A.load(input_run / "metrics.json")
        assert old_metrics["candidate"] == "original" and old_metrics["role"] == "matched_original"
        assert old_metrics["label_fraction"] == 1.0 and old_metrics["train_people"] == protocol["prior_people"]
        baseline_budgets[str(seed)] = dict(epochs=old_metrics["refit"]["epochs_ran"], steps=old_metrics["refit"]["steps"])
        checkpoint_hashes[str(seed)] = inp["checkpoint_sha256"]
        original = A.arrays(inp["prediction_path"])
        ids = original["start"][:, None] + np.arange(400)
        assert np.array_equal(original["predictions"], original["probabilities"].argmax(-1))
        ranges = A.reference_ranges(original["timestamp_ms"], ids, np.zeros_like(ids))
        predicted, corrected = A.reference_decode(original["probabilities"], ranges, protocol["candidate"], stats)
        predicted = predicted.reshape(original["labels"].shape)
        corrected = corrected.reshape(original["probabilities"].shape)
        saved_path = run / "predictions/test_predictions.npz"
        saved = A.arrays(saved_path)
        assert A.sha(saved_path) == result["prediction_sha256"]
        for key in ["labels", "timestamp_ms", "start"]:
            assert np.array_equal(saved[key], original[key]), (seed, key)
        assert np.array_equal(saved["original_probabilities"], original["probabilities"])
        assert np.array_equal(saved["original_predictions"], original["predictions"])
        assert np.array_equal(saved["predictions"], predicted)
        assert np.array_equal(saved["probabilities"], corrected)
        assert np.array_equal(corrected.argmax(-1), predicted)
        assert np.allclose(corrected.sum(-1), 1., atol=1e-14, rtol=0)
        assert np.array_equal(saved["sample_ids"], ids)
        assert str(saved["subject_id"]) == "甲" and str(saved["split"]) == "outer_re_evaluation"
        assert str(saved["base_checkpoint"]) == str(base_ckpt)
        assert str(saved["run_id"]) == run.name
        point = A.point_metrics(original["labels"], predicted)
        baseline_point = A.point_metrics(original["labels"], original["predictions"])
        post_temporal = temporal.evaluate(original["labels"], predicted, original["timestamp_ms"])
        baseline_temporal = temporal.evaluate(original["labels"], original["predictions"], original["timestamp_ms"])
        A.compare(result["point"], point)
        A.compare(result["baseline_point"], baseline_point)
        A.compare(baseline_point["macro_f1"], old_metrics["macro_f1"])
        A.compare(result["temporal"], post_temporal)
        A.compare(result["baseline_temporal"], baseline_temporal)
        A.compare(result["delta_macro_f1"], point["macro_f1"] - baseline_point["macro_f1"])
        A.compare(result["all_source_statistics"], stats)
        A.compare(result["sequence_ranges"], ranges)
        A.compare(A.load(run / "artifacts/temporal_metrics.json"), post_temporal)
        A.compare(A.load(run / "artifacts/per_class_metrics.json"), point["per_class"])
        for name in ["best_val.pt", "last.pt"]:
            state = torch.load(run / "checkpoints" / name, map_location="cpu", weights_only=False)
            assert state["epoch"] == state["global_step"] == 0 and state["seed"] == seed
            assert state["model_state_dict"] == state["optimizer_state_dict"] == state["scheduler_state_dict"] == {}
            assert state["base_model"] == inp and state["selected_candidate"] == protocol["candidate"]
            assert state["freeze_sha256"] == A.sha(final_frozen_path)
            A.compare(state["statistics"], stats)
        with (run / "predictions/test_predictions.csv").open(newline="") as f:
            count = 0
            for i, row in enumerate(csv.DictReader(f)):
                assert row["subject_id"] == "甲" and row["split"] == "outer_re_evaluation" and row["run_id"] == run.name
                assert int(row["sample_id"]) == ids.reshape(-1)[i]
                assert int(row["ground_truth"]) == original["labels"].reshape(-1)[i]
                assert int(row["prediction"]) == predicted.reshape(-1)[i]
                assert int(row["original_prediction"]) == original["predictions"].reshape(-1)[i]
                assert float(row["timestamp_ms"]) == original["timestamp_ms"].reshape(-1)[i]
                assert row["base_checkpoint"] == str(base_ckpt)
                for c in range(4):
                    assert float(row["p" + str(c)]) == corrected.reshape(-1, 4)[i, c]
                    assert float(row["original_p" + str(c)]) == original["probabilities"].reshape(-1, 4)[i, c]
                count += 1
            assert count == predicted.size
            checked_rows += count
        rows.append(dict(seed=seed, run_id=run.name, input_run_id=input_run.name,
            macro_f1=point["macro_f1"], baseline_macro_f1=baseline_point["macro_f1"],
            delta_macro_f1=point["macro_f1"] - baseline_point["macro_f1"], accuracy=point["accuracy"],
            baseline_accuracy=baseline_point["accuracy"], segment_f1_at_25=post_temporal["segmental"]["f1_at_25"]["f1"],
            baseline_segment_f1_at_25=baseline_temporal["segmental"]["f1_at_25"]["f1"],
            elapsed_decode_seconds=result["elapsed_decode_seconds"]))
        assert (run / "summary.md").exists() and (run / "metrics.csv").exists()
    assert all(budget == baseline_budgets["42"] for budget in baseline_budgets.values())
    assert all(budget == dict(epochs=4, steps=68) for budget in baseline_budgets.values())
    for key, aggregate in summary["aggregate"].items():
        a = np.asarray([r[key] for r in rows])
        A.compare(aggregate, dict(mean=float(a.mean()), sample_std=float(a.std(ddof=1))))
    with (exp / "aggregate_results.csv").open(newline="") as f:
        aggregate_rows = list(csv.DictReader(f))
    assert len(aggregate_rows) == 3
    for saved, ref in zip(aggregate_rows, rows):
        for key, value in ref.items():
            A.compare(float(saved[key]) if isinstance(value, (int, float)) else saved[key], value)
    assert all(A.sha(p) == expected for p, expected in source_frozen["files"].items())
    assert all(A.sha(p) == expected for p, expected in final_frozen["files"].items())
    audit = dict(status="passed", completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        elapsed_audit_seconds=time.monotonic() - start_time, auditor_sha256=A.sha(__file__),
        independent_reference_sha256=A.sha(Path(A.__file__)), source_audit_sha256=A.sha(source_exp / "audit.json"),
        final_freeze_sha256=A.sha(final_frozen_path), source_selection_sha256=A.sha(source_exp / "selection.json"),
        final_summary_sha256=A.sha(exp / "summary.json"),
        selected_candidate=protocol["candidate"], confirmation_seeds=[42, 43, 44],
        all_source_class_counts=stats["class_counts"].tolist(), all_source_prior=stats["prior"].tolist(),
        verified_base_model_budgets=baseline_budgets, verified_base_checkpoint_hashes=checkpoint_hashes,
        independently_recomputed_rows=rows, checked_pointwise_csv_rows=checked_rows, frozen_files_verified=frozen_files,
        checks=dict(source_candidate_unchanged=True, passed_source_audit_used_as_gate=True,
            final_freeze_precedes_outer_array_access=True, source_computation_codes_and_inputs_unchanged=True,
            all_source_frozen_files_currently_match=True, all_final_frozen_inputs_unchanged=True,
            all_source_statistics_rebuilt_without_Liu=True, only_one_fixed_candidate_on_outer=True,
            original_checkpoints_immutable_since_prior_audit=True, zero_training_steps_and_no_neural_forward=True,
            all_three_seeds_retained=True, corrected_probabilities_exact_independent_recalculation=True,
            all_predictions_exact=True, all_point_and_temporal_metrics_recomputed=True,
            originals_and_corrected_probabilities_preserved=True, aggregates_and_sample_SD_recomputed=True,
            no_candidate_changes_or_hyperparameter_search_by_auditor=True))
    A.dump(exp / "audit.json", audit)
    for seed in protocol["confirmation_seeds"]:
        A.dump(ROOT / "runs" / (protocol["run_prefix"] + str(seed)) / "artifacts/final_audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
