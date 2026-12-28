"""Independent CPU audit of the fixed source-only temporal decoding screen.

Never loads Liu arrays or predictions. Reference decoding below does not import
the experimental method module. Original source labels estimate each training
prior only after deduplicating the covered raw sample indices.
"""
from __future__ import annotations

import os
for _name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import csv
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
PHASES = ["entry_catch", "pull_drive", "exit_release", "recovery"]
GRID = [{"id": "identity", "kind": "identity"}]
GRID += [{"id": "mean" + str(w), "kind": "mean", "width": w} for w in [3, 5, 9, 15]]
GRID += [{"id": n, "kind": "viterbi", "weight": w} for n, w in [("viterbi01", .1), ("viterbi03", .3), ("viterbi10", 1.)]]
GRID += [{"id": n, "kind": "logprior", "weight": w} for n, w in [("logprior01", .1), ("logprior03", .3)]]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def arrays(path):
    with np.load(path) as z:
        return {key: z[key] for key in z.files}


def reference_ranges(t, ids, session):
    t, ids, session = [np.asarray(a).reshape(-1) for a in [t, ids, session]]
    assert len(t) == len(ids) == len(session) and len(t)
    cut = [0]
    for i in range(1, len(t)):
        if abs(float(t[i] - t[i - 1]) - 10.) > 1e-3 or ids[i] != ids[i - 1] + 1 or session[i] != session[i - 1]:
            cut.append(i)
    cut.append(len(t))
    return list(zip(cut[:-1], cut[1:]))


def source_coverage(row):
    assert row["athlete_id"] in ["乙", "丙", "丁"]
    path = Path(row["aligned_npz"])
    assert sha(path) == row["aligned_npz_sha256"]
    raw = arrays(path)
    valid = raw["valid_supervision"] & (raw["phase_id"] > 0)
    y = np.where(valid, raw["phase_id"] - 1, -100)
    t = raw["timestamp_ms"]
    session = raw["continuous_segment_id"]
    cuts = [0] + [i for i in range(1, len(t)) if t[i] - t[i - 1] > 15 or session[i] != session[i - 1]] + [len(t)]
    cover = np.zeros(len(t), bool)
    starts = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        for start in range(a, b - 399, 200):
            if int((y[start:start + 400] >= 0).sum()) < 380:
                continue
            assert np.allclose(np.diff(t[start:start + 400]), 10., rtol=0, atol=1e-3)
            starts.append(start)
            cover[start:start + 400] = True
    ids = np.flatnonzero(cover)
    counted = cover & (y >= 0)
    counts = np.bincount(y[counted], minlength=4)
    good_pair = counted[:-1] & counted[1:]
    good_pair &= np.isclose(np.diff(t), 10., rtol=0, atol=1e-3) & (np.diff(session) == 0)
    transitions = np.zeros((4, 4), np.int64)
    for left, right in zip(y[:-1][good_pair], y[1:][good_pair]):
        transitions[left, right] += 1
    return dict(ids=ids, labels=y[ids], timestamp_ms=t[ids], continuous_segment_id=session[ids],
                starts=np.asarray(starts), class_counts=counts, transition_counts=transitions,
                raw_y=y, raw_t=t, raw_session=session)


def reference_stats(records):
    counts = sum(r["class_counts"] for r in records)
    transition_counts = sum(r["transition_counts"] for r in records)
    return dict(class_counts=counts, transition_counts=transition_counts,
                prior=(counts.astype(float) + 1.) / (float(counts.sum()) + 4.),
                transition=(transition_counts.astype(float) + 1.) / (transition_counts.sum(1)[:, None] + 4.))


def reference_decode(prob, ranges, candidate, stats):
    original = np.asarray(prob, np.float64).reshape(-1, 4)
    emission = original.copy()
    predicted = np.empty(len(original), np.int64)
    for start, stop in ranges:
        p = original[start:stop]
        n = len(p)
        if candidate["kind"] == "mean":
            radius = candidate["width"] // 2
            # Independent direct-window sums, rather than the implementation's cumsum.
            for i in range(n):
                emission[start + i] = p[max(0, i - radius):min(n, i + radius + 1)].mean(0)
        elif candidate["kind"] == "logprior":
            score = np.log(np.clip(p, 1e-12, None)) + candidate["weight"] * np.log(stats["prior"])
            normalizer = score.max(1, keepdims=True)
            numerator = np.exp(score - normalizer)
            emission[start:stop] = numerator / numerator.sum(1, keepdims=True)
        if candidate["kind"] != "viterbi":
            predicted[start:stop] = emission[start:stop].argmax(1)
            continue
        weight = candidate["weight"]
        obs = np.log(np.clip(p, 1e-12, None))
        transition = weight * np.log(stats["transition"])
        value = obs[0] + weight * np.log(stats["prior"])
        back = np.zeros((n, 4), np.int64)
        for i in range(1, n):
            next_value = np.empty(4)
            for state in range(4):
                options = value + transition[:, state]
                prior_state = int(np.argmax(options))
                back[i, state] = prior_state
                next_value[state] = options[prior_state] + obs[i, state]
            value = next_value
        predicted[stop - 1] = int(np.argmax(value))
        for i in range(n - 1, 0, -1):
            predicted[start + i - 1] = back[i, predicted[start + i]]
    return predicted, emission


def point_metrics(y, predicted):
    y, predicted = np.asarray(y).reshape(-1), np.asarray(predicted).reshape(-1)
    valid = y >= 0
    y, predicted = y[valid], predicted[valid]
    cm = np.zeros((4, 4), np.int64)
    np.add.at(cm, (y, predicted), 1)
    diagonal = cm.diagonal().astype(float)
    support, predicted_count = cm.sum(1), cm.sum(0)
    precision = np.divide(diagonal, predicted_count, out=np.zeros(4), where=predicted_count > 0)
    recall = np.divide(diagonal, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * diagonal, support + predicted_count, out=np.zeros(4), where=support + predicted_count > 0)
    accuracy = float(diagonal.sum() / support.sum())
    return dict(accuracy=accuracy, balanced_accuracy=float(recall[support > 0].mean()),
                macro_f1=float(f1.mean()), micro_f1=accuracy, weighted_f1=float((f1 * support).sum() / support.sum()),
                precision=float(precision.mean()), recall=float(recall.mean()), f1=float(f1.mean()),
                support=int(support.sum()), confusion_matrix=cm.tolist(),
                per_class={name: dict(precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]), support=int(support[i]))
                           for i, name in enumerate(PHASES)})


def compare(actual, expected, path="root"):
    if isinstance(expected, dict):
        for key, value in expected.items():
            assert key in actual, (path, key)
            compare(actual[key], value, path + "." + key)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=path)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, path + "[" + str(index) + "]")
    elif isinstance(expected, (int, float, np.number)):
        assert abs(float(actual) - float(expected)) <= 1e-12, (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=ROOT / "experiments/kayakphase_temporal_decode/20261030_source_only")
    args = parser.parse_args()
    exp = args.experiment
    started = time.monotonic()
    frozen = load(exp / "source_protocol_frozen.json")
    protocol = yaml.safe_load((ROOT / "configs/kayakphase_temporal_decode_20261030/protocol.yaml").read_text())
    assert frozen["protocol"] == protocol and protocol["candidates"] == GRID
    assert frozen["source_only"] and not frozen["outer_arrays_accessed"]
    assert protocol["source_people"] == ["乙", "丙", "丁"] and protocol["source_slugs"] == ["p02", "p03", "p04"]
    assert protocol["outer_person"] == "甲" and protocol["adaptive_grid_extension"] == "prohibited"
    run = ROOT / "runs" / protocol["run_id"]
    original = ROOT / "runs" / protocol["source_run_id"]
    summary = load(exp / "source_summary.json")
    assert summary == load(run / "metrics.json")
    assert not summary["outer_accessed"] and summary["model_training_steps"] == 0 and summary["trainable_parameter_change"] == 0
    assert summary["frozen_input_hashes_unchanged"]
    assert all(sha(path) == expected for path, expected in frozen["files"].items())
    assert not (exp / "outer_access.json").exists()
    manifest = load(ROOT / "data/manifests/kayak_phase_v2_four_20260912/frozen_manifest.json")
    source_rows = {r["slug"]: r for r in manifest["sessions"] if r["athlete_id"] in protocol["source_people"]}
    coverage = {slug: source_coverage(row) for slug, row in source_rows.items()}
    saved_stats = load(run / "artifacts/fold_statistics.json")
    orig_metrics = load(original / "metrics.json")
    assert orig_metrics["status"] == "completed_source_only" and not orig_metrics["outer_test_evaluated"]
    inputs, input_ranges = {}, {}
    for slug in protocol["source_slugs"]:
        reference = coverage[slug]
        got = saved_stats["people"][slug]
        compare(got, dict(subject_id=source_rows[slug]["athlete_id"], class_counts=reference["class_counts"],
            transition_counts=reference["transition_counts"], covered_samples=len(reference["ids"]),
            valid_samples=int((reference["labels"] >= 0).sum()), training_windows=len(reference["starts"]),
            covered_indices_sha256=hashlib.sha256(reference["ids"].astype("<i8").tobytes()).hexdigest()))
        assert sha(got["coverage_path"]) == got["coverage_sha256"]
        saved_coverage = arrays(got["coverage_path"])
        for key, expected in [("indices", reference["ids"]), ("labels", reference["labels"]),
                ("timestamp_ms", reference["timestamp_ms"]), ("continuous_segment_id", reference["continuous_segment_id"]),
                ("training_window_start", reference["starts"])]:
            assert np.array_equal(saved_coverage[key], expected), (slug, key)
        d = arrays(original / "predictions" / ("inner_" + slug + "_best.npz"))
        ids = d["start"][:, None] + np.arange(400)
        assert np.array_equal(d["labels"], reference["raw_y"][ids])
        assert np.array_equal(d["timestamp_ms"], reference["raw_t"][ids])
        assert np.array_equal(d["predictions"], d["probabilities"].argmax(-1))
        assert len(np.unique(ids)) == ids.size and np.isfinite(d["probabilities"]).all()
        assert np.allclose(d["probabilities"].sum(-1), 1., atol=3e-7, rtol=0)
        # Split by input metadata, with no ground-truth labels passed into the splitter.
        input_ranges[slug] = reference_ranges(d["timestamp_ms"], ids, reference["raw_session"][ids])
        assert len(input_ranges[slug]) == 1, "Current three source recordings are each contiguous."
        inputs[slug] = d
        others = [s for s in protocol["source_slugs"] if s != slug]
        statistics = reference_stats([coverage[s] for s in others])
        compare(saved_stats["folds"][slug], {**statistics, "validation_slug": slug, "training_slugs": others,
            "training_people": [source_rows[s]["athlete_id"] for s in others]})
        assert source_rows[slug]["athlete_id"] not in saved_stats["folds"][slug]["training_people"]
    temporal_path = ROOT / "scripts/eval/temporal_segmentation_metrics_20260913.py"
    spec = importlib.util.spec_from_file_location("locked_source_temporal_metrics_audit", temporal_path)
    temporal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(temporal)
    scores, prediction_files, csv_rows = [], 0, 0
    assert [r["candidate"] for r in summary["results"]] == GRID
    maximum_emission_error = 0.
    for candidate, result in zip(GRID, summary["results"]):
        fold_scores = []
        for slug in protocol["source_slugs"]:
            d, fold = inputs[slug], result["folds"][slug]
            statistics = reference_stats([coverage[s] for s in protocol["source_slugs"] if s != slug])
            predicted, emission = reference_decode(d["probabilities"], input_ranges[slug], candidate, statistics)
            target_shape = d["labels"].shape
            predicted = predicted.reshape(target_shape)
            emission = emission.reshape(d["probabilities"].shape)
            path = Path(fold["prediction_path"])
            assert path == run / "predictions" / (candidate["id"] + "_" + slug + ".npz")
            assert sha(path) == fold["prediction_sha256"] and sha(fold["csv_path"]) == fold["csv_sha256"]
            got = arrays(path)
            for key in ["labels", "probabilities", "timestamp_ms", "start"]:
                assert np.array_equal(got[key], d[key]), (candidate, slug, key)
            assert np.array_equal(got["predictions"], predicted), (candidate, slug)
            error = float(np.abs(got["emission_probabilities"] - emission).max())
            assert error < 1e-10, (candidate, slug, error)
            maximum_emission_error = max(maximum_emission_error, error)
            ids = d["start"][:, None] + np.arange(400)
            assert np.array_equal(got["sample_index"], ids)
            assert str(got["subject_id"]) == source_rows[slug]["athlete_id"]
            assert str(got["split"]) == "source_validation" and str(got["run_id"]) == protocol["run_id"]
            assert str(got["checkpoint"]) == str(original / "checkpoints" / ("inner_" + slug + "_best.pt"))
            assert "not Viterbi state marginals" in str(got["probability_semantics"])
            if candidate["kind"] == "viterbi":
                assert np.array_equal(got["emission_probabilities"], d["probabilities"].astype(float))
            expected_point = point_metrics(d["labels"], predicted)
            expected_temporal = temporal.evaluate(d["labels"], predicted, d["timestamp_ms"])
            compare(fold["point"], expected_point)
            compare(fold["temporal"], expected_temporal)
            compare(fold["sequence_ranges"], input_ranges[slug])
            if candidate["id"] == "identity":
                assert np.array_equal(predicted, d["predictions"])
                compare(expected_point["macro_f1"], orig_metrics["per_person"][source_rows[slug]["athlete_id"]])
            fold_scores.append(expected_point["macro_f1"])
            with Path(fold["csv_path"]).open(newline="") as f:
                total = 0
                for i, row in enumerate(csv.DictReader(f)):
                    assert row["sample_id"] == slug + ":" + str(ids.reshape(-1)[i])
                    assert row["subject_id"] == source_rows[slug]["athlete_id"]
                    assert row["split"] == "source_validation" and row["run_id"] == protocol["run_id"]
                    assert int(row["ground_truth"]) == int(d["labels"].reshape(-1)[i])
                    assert int(row["prediction"]) == int(predicted.reshape(-1)[i])
                    assert float(row["timestamp_ms"]) == d["timestamp_ms"].reshape(-1)[i]
                    for c in range(4):
                        assert float(row["p" + str(c)]) == float(d["probabilities"].reshape(-1, 4)[i, c])
                        assert float(row["emission_p" + str(c)]) == float(got["emission_probabilities"].reshape(-1, 4)[i, c])
                    total += 1
                assert total == predicted.size
                csv_rows += total
            prediction_files += 1
        mean = sum(fold_scores) / 3.
        compare(result["mean_macro_f1"], mean)
        scores.append(mean)
    selection = load(exp / "selection.json")
    assert selection == summary["selection"]
    best = max(range(len(scores)), key=lambda i: scores[i])
    assert selection["selected_candidate"] == GRID[best]
    compare(selection["mean_macro_f1"], scores[best])
    compare(selection["identity_mean_macro_f1"], scores[0])
    compare(scores[0], orig_metrics["score"])
    compare(selection["delta"], scores[best] - scores[0])
    assert selection["eligible_for_outer"] == (scores[best] - scores[0] > protocol["improvement_required"])
    assert not selection["outer_accessed"] and selection["requires_separate_outer_authorization"]
    assert selection["protocol_freeze_sha256"] == sha(exp / "source_protocol_frozen.json")
    for name in ["last.pt", "best_val.pt"]:
        state = torch.load(run / "checkpoints" / name, map_location="cpu", weights_only=False)
        assert state["selection"] == selection and state["epoch"] == state["global_step"] == 0
        assert state["model_state_dict"] == state["optimizer_state_dict"] == state["scheduler_state_dict"] == {}
        compare(state["all_source_statistics"], reference_stats(list(coverage.values())))
    audit = dict(status="passed", completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        audit_seconds=time.monotonic() - started, auditor_sha256=sha(__file__), source_run_id=protocol["source_run_id"],
        source_people=protocol["source_people"], current_outer_arrays_accessed=False,
        independently_recomputed_candidates=len(scores), independently_recomputed_predictions=prediction_files,
        checked_csv_rows=csv_rows, maximum_float64_emission_error=maximum_emission_error,
        identity_macro_f1=scores[0], selected_candidate=GRID[best], selected_source_macro_f1=scores[best],
        delta_pp=100 * (scores[best] - scores[0]), eligible_for_outer=selection["eligible_for_outer"],
        checks=dict(input_hashes_unchanged=True, source_statistics_raw_coverage_deduplicated=True,
            heldout_person_excluded_from_transition_and_prior=True, input_continuity_not_ground_truth_segmentation=True,
            all_three_input_streams_contiguous=True, unknown_label_scoring_only=True, identity_exact=True,
            every_decoded_label_independent_reference_exact=True, probability_semantics_preserved=True,
            point_metrics_independent_confusion_recalculation=True, temporal_metrics_locked_evaluator_recalculation=True,
            equal_weight_source_selection_and_first_tie=True, all_candidates_retained=True,
            decoder_checkpoints_no_new_neural_weights=True),
        source_protocol_sha256=sha(exp / "source_protocol_frozen.json"), source_summary_sha256=sha(exp / "source_summary.json"),
        selection_sha256=sha(exp / "selection.json"))
    dump(exp / "audit.json", audit)
    dump(run / "artifacts/source_audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
