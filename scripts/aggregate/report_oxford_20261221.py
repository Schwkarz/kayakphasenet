#!/usr/bin/env python3
"""Read-only audit of nested LOSO archives and full-label system comparisons.

From the project root:
    python -B scripts/aggregate/report_oxford_20261221.py [folder] [target]
Never loads a model or performs inference. Output is written only after checks pass.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

import pretrained_history_20261221 as history
from pretrained_history_20261221 import (
    METRICS, PHASES, SEEDS, SUPPORT, check, same, stat, table,
)
from report_other_pretrained_imu_pilot import recount
from report_phase_comparison import score
from report_slip_scan import read, sha

PRIOR = Path("experiments/phase_loso/20261218/nested_v1")
FOLDER = Path("experiments/oxford_compare/20261221/gpu_v1")
TARGET = Path("paper/results/20261221_oxford")
STAGES = {**history.STAGES, "076": ("H0", "H1", "H2", "L0", "L4")}
PEERS = (("H1", "H2"), ("L3", "L4"), ("S4", "S8", "S12"))
FIELDS = dict(session_id="session", sample_index="idx", timestamp_ms="t",
              ground_truth="y", segment="seg")
STATS = ("macro", "accuracy", "balanced", "seg25", "boundary200", *PHASES)
CONTRASTS = (
    ("H1", "H2", "Oxford pretraining vs random frozen"),
    ("L3", "L4", "LIMU-BERT first iteration vs random frozen"),
    ("E2", "APRETRAIN", "SLIP pretraining vs random frozen, 028 only"),
    ("H1", "H0", "Oxford vs input control"),
    ("H2", "H0", "Oxford random frozen vs input control"),
    ("L3", "L0", "LIMU-BERT vs six-axis 20 Hz input"),
    ("L4", "L0", "LIMU-BERT random frozen vs six-axis 20 Hz input"),
    ("S12", "E2", "replication across stages, separate runs"),
    ("S4", "S12", "SLIP depth"),
    ("S8", "S12", "SLIP depth"),
    ("L3", "S12", "pretrained systems"),
    ("H1", "S12", "pretrained systems"),
    ("H1", "L3", "pretrained systems"),
    *((m, "E0", "system vs raw supervised TCN")
      for m in ("E2", "APRETRAIN", "S4", "S8", "S12", "L3", "L0", "L4", "H0", "H1", "H2")),
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def variant(b, seed):
    return f"{b}s{seed}" if b in ("H2", "L4") else b


def point_scores(y, p):
    check(y.shape == p.shape and np.isin(y, [-100, 0, 1, 2, 3]).all(), "phase labels")
    y, p = y[y >= 0].astype(int), p[y >= 0]
    check(np.isin(p, range(4)).all(), "phase predictions")
    cm = np.bincount(4 * y + p.astype(int), minlength=16).reshape(4, 4)
    n, tp = cm.sum(axis=1), cm.diagonal()
    check((n > 0).all(), "missing phase")
    f1 = 200 * tp / (n + cm.sum(axis=0))
    accuracy = float(100 * tp.sum() / n.sum())
    return cm, dict(macro=float(f1.mean()), accuracy=accuracy, micro=accuracy,
                    balanced=float(100 * np.mean(tp / n)), weighted=float(np.average(f1, weights=n)),
                    **dict(zip(PHASES, map(float, f1))))


def inspect_cache(folder, models, anchors):
    path = folder / "features.json"
    archive = read(path)
    check(archive["status"] == "passed" and not archive.get("pilot") and archive["repeat_exact"], path)
    archive["_sha"] = sha(path)
    archive["_lock"] = read(folder / "locked_sources.json")
    if "H1" in models:
        nets = archive["model"]
        check(len(nets) == len({n["before"] for n in nets.values()}) == 7, path)
        for name, net in nets.items():
            check(net["before"] == net["after"] and (net["initial"] != net["before"]) == (name == "H1"), name)
        check(nets["H1"]["pretrained"] and nets["H1"]["before"] == archive["synthetic"]["info"]["before"], path)
        for s in SEEDS:
            check(nets[f"H2s{s}"]["seed"] == s and nets[f"L4s{s}"]["depth"] == 1, (path, s))
    dims = {}
    widths = dict(S4=768, S8=768, S12=768, L3=72, H0=3, H1=64, H2=64, L0=6, L4=72)
    names = {(b, variant(b, seed)) for b in models for seed in SEEDS}
    check(len(archive["files"]) == len(names) * 8, path)
    for (b, name), h, role in product(sorted(names), SUPPORT, ("train", "eval")):
        key = f"{name}_{h}_{role}"
        rec = archive["files"][key]
        p, meta = Path(rec["path"]), rec["metadata"]
        check(sha(p) == rec["sha"] and (meta["branch"], meta["role"]) == (b, role), key)
        check(meta["person"] == h and meta["plan"] == archive["plan"], key)
        if "H1" in models:
            check(meta["variant"] == name and meta["weights"] ==
                  (archive["synthetic"]["checkpoint_sha"] if b == "H1" else None), key)
            if name in nets:
                check(meta["model"]["before"] == nets[name]["before"], key)
        check(rec["key"] == digest(json.dumps(meta, sort_keys=True)), key)
        with np.load(p, allow_pickle=False) as z:
            check(str(z["subject"]) == h and str(z["key"]) == rec["key"], key)
            x = z["features"]
            check(x.ndim == 3 and np.isfinite(x).all() and x.shape[2] == 50, key)
            check(dims.setdefault(b, x.shape[1]) == x.shape[1] == widths[b], key)
            sample = {k: z[name] for k, name in FIELDS.items()}
        a = anchors.setdefault((h, role), sample)
        check(all(np.array_equal(a[k], sample[k]) for k in FIELDS), (key, "labels/time/index"))
        idx, y = a["sample_index"], a["ground_truth"]
        check(idx.shape == y.shape == (len(x), 400) and (np.diff(idx) == 1).all(), key)
        check(np.array_equal(idx[:, 0], meta["starts"]) and str(a["session_id"]) == meta["session"], key)
        check(np.isin(y, [-100, 0, 1, 2, 3]).all() and ((y >= 0).sum(1) >= 380).all(), key)
        if role == "eval":
            check(np.unique(idx).size == idx.size and (y >= 0).sum() == SUPPORT[h], key)
    archive["_dims"] = dims
    return archive


def verify_split(p, b, h, train, cache, m):
    src = p / "artifacts"
    a, sel, final, trace, inputs = [
        read(src / (x + ".json")) for x in ("audit", "selection", "refit_lock", "opens", "inputs")
    ]
    check(a["status"] == "passed" and a["test_calls"] == 1 and a["test_after_lock"]
          and a["inner_replay_exact"] and a["test_sha"] == final["sha"] == m["checkpoint_sha"], p)
    check([x["validation"] for x in m["inner"]] == train and sel["inner"] == m["inner"], p)
    best = max(m["inner"], key=lambda x: x["best_macro"])
    check(sha(p / "checkpoints/best_val.pt") == best["sha"] and sel["best_inner"] == best["validation"], p)
    epoch = median(x["best_epoch"] for x in m["inner"])
    check(epoch == sel["epoch"] == a["selection"] == m["selected_epoch"] == final["epochs"], p)
    check(final["validation"] is None and final["checkpoint"] == m["checkpoint"] == "checkpoints/last.pt"
          and all(m[k] == final[k] for k in ("orders", "weights", "initial", "train")), p)
    expected = []
    for v in train:
        expected.extend((v, u, "train") for u in train if u != v)
        expected.append((v, v, "eval"))
    expected.extend(("refit", u, "train") for u in train)
    expected.append(("test", h, "eval"))
    events = trace["logical"]
    check([(e["fit"], e["person"], e["role"]) for e in events] == expected, (p, "split"))
    check(all(e["locked_sha"] is None for e in events[:-1]) and events[-1]["locked_sha"] == final["sha"], p)
    check(set(inputs) == {e["key"] for e in events}, p)
    allowed = set()
    for rec in events:
        k = f"{b}_{rec['person']}_{rec['role']}"
        source = f"{variant(b, m['seed'])}_{rec['person']}_{rec['role']}"
        check(rec["key"] == k and inputs[k] == cache["files"][source], (p, k))
        allowed.add((rec["fit"], inputs[k]["path"]))
    for v in train + ["test"]:
        stem = "test" if v == "test" else "inner_" + v
        allowed.add((v, str(p / f"predictions/{stem}.npz")))
    # The archived 'open' hook stored the remote absolute root, even on a local mirror.
    def event_path(fit, path):
        path = Path(path)
        return fit, str(path).split("/kayak/")[-1] if path.is_absolute() else str(path)
    check({event_path(e["fit"], e["path"]) for e in trace["opens"]}
          == {event_path(*a) for a in allowed}, (p, "file access"))
    return m["inner"] + [final]


def verify_fit(p, m, fit, rows, anchors):
    v = fit["validation"]
    label = v or "refit"
    check(fit["train"] == [u for u in m["train"] if u != v] and fit["initial"] == m["initial"], p)
    check(len(fit["orders"]) == fit["epochs"] == len(rows) > 0, (p, label))
    check([int(r["epoch"]) for r in rows] == list(range(1, len(rows) + 1)), (p, label))
    y = np.concatenate([anchors[u, "train"]["ground_truth"] for u in fit["train"]])
    n = np.bincount(y[y >= 0], minlength=4)
    check(np.allclose(fit["weights"], n.sum() / (4 * n), rtol=1e-6, atol=1e-6), p)
    ck = "inner_" + v if v else "last"
    check(fit["checkpoint"] == f"checkpoints/{ck}.pt" and sha(p / fit["checkpoint"]) == fit["sha"], p)
    if v:
        best, epoch = -1, 0
        for j, row in enumerate(rows, 1):
            if float(row["macro_f1"]) > best + 1e-6:
                best, epoch = float(row["macro_f1"]), j
        check(best == fit["best_macro"] and epoch == fit["best_epoch"]
              and len(rows) == min(60, epoch + 10), (p, label, "selection"))
    else:
        check(all(not row["val_loss"] and not row["macro_f1"] for row in rows), (p, label))
    target = v or m["test"]
    path = p / "predictions" / (f"inner_{v}.npz" if v else "test.npz")
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    check(str(d["run_id"]) == p.name and str(d["checkpoint"]) == fit["checkpoint"]
          and str(d["subject_id"]) == target and str(d["split"]) == ("validation" if v else "test"), path)
    check(all(np.array_equal(d[k], value) for k, value in anchors[target, "eval"].items()), path)
    prob, pred, y = d["probability"], d["prediction"], d["ground_truth"]
    check(prob.shape == (*y.shape, 4) and np.isfinite(prob).all() and (prob >= 0).all()
          and np.allclose(prob.sum(-1), 1, rtol=0, atol=1e-6)
          and np.array_equal(prob.argmax(-1), pred) and np.array_equal(d["valid"], y >= 0), path)
    cm, vals = point_scores(y, pred)
    same(vals["macro"], 100 * (fit["best_macro"] if v else m["macro_f1"]), path)
    if v:
        return
    check(cm.tolist() == m["confusion_matrix"] and set(m["per_class"]) == set(PHASES), p)
    check(cm.sum() == m["support"] == m["temporal"]["valid_samples"] == SUPPORT[target], p)
    reference = dict(score(m), weighted=100 * m["weighted_f1"], micro=100 * m["micro_f1"])
    for k, value in vals.items():
        same(value, reference[k], (path, k))
    errors = recount(d, m)
    check(max(errors.values()) < 1e-10, (p, errors))
    return reference, errors, cm


def crosscheck(fits, models):
    """Order hashes from all four fits, including each inner validation."""
    groups = [group for group in PEERS if set(group) <= set(models)]
    for s, h in product(SEEDS, SUPPORT):
        for v in ("refit", *(x for x in SUPPORT if x != h)):
            batch = {b: fits[b, s, h, v] for b in models}
            longest = max((r["orders"] for r in batch.values()), key=len)
            for b, r in batch.items():
                check(r["orders"] == longest[:r["epochs"]] and r["weights"] == batch[models[0]]["weights"],
                      (b, s, h, v, "sample order or class weights"))
            for group in groups:
                check(len({batch[b]["initial"] for b in group}) == 1, (group, s, h, v, "head initialization"))
    for b in models:
        check(len({fits[b, s, h, "refit"]["initial"] for s in SEEDS for h in SUPPORT}) == len(SEEDS), b)
        for s in SEEDS:
            check(len({fits[b, s, h, "refit"]["initial"] for h in SUPPORT}) == 1, (b, s))


def verify_run(stage, slot, idx, cache, anchors, registry, fits, prior):
    b, s, h = slot
    p = Path(read(idx)["run"])
    c, m = read(p / "config.yaml"), read(p / "metrics.json")
    train = [x for x in SUPPORT if x != h]
    check(all((x["branch"], x["seed"], x["test"]) == slot and x["train"] == train for x in (c, m)), p)
    check(m["run_id"] == p.name and c["subjects"] == list(SUPPORT)
          and c["manifest_sha256"] == cache["manifest"] and c["protocol_sha"] == cache["plan"]
          and c["feature_archive_sha"] == cache["_sha"], p)
    spec = dict(seeds=list(SEEDS), excluded=["戊", "己"], fraction=1, augmentation=False, batch=16,
                optimizer="AdamW", epochs=60, patience=10, lr=.001, weight_decay=.0001, clip=5)
    check(all(c[k] == v for k, v in spec.items()) and c["precision"] == "deterministic GPU FP32, no AMP, no TF32", p)
    check(m["head_parameters"] == 1580292 + 258 * cache["_dims"][b], (p, "head"))
    sources = read(p / "artifacts/source_sha256.json")
    check(sources == cache["_lock"] and all(sha(p / "artifacts/source" / f) == v for f, v in sources.items()), p)
    check(len(registry[p.name]) == 1, (p, "registry"))
    reg = registry[p.name][0]
    check((reg["model"], int(reg["seed"]), reg["status"]) == (b, s, "completed")
          and reg["checkpoint"].endswith(str(p / "checkpoints/last.pt")), p)
    same(float(reg["test_metric"]), m["macro_f1"], p)
    logs = defaultdict(list)
    with (p / "metrics.csv").open() as stream:
        for row in csv.DictReader(stream):
            logs[row["fit"]].append(row)
    check(set(logs) == set(train + ["refit"]), p)
    for f in verify_split(p, b, h, train, cache, m):
        label = f["validation"] or "refit"
        out = verify_fit(p, m, f, logs[label], anchors)
        fits[b, s, h, label] = f
    vals, errors, cm = out  # Last fit is always the outer refit.
    files = ["metrics.json", "metrics.csv", "config.yaml", "predictions/test.npz",
             "checkpoints/last.pt", "checkpoints/best_val.pt",
             *(f"artifacts/{name}.json" for name in
               ("inputs", "audit", "runtime", "opens", "selection", "refit_lock", "source_sha256")),
             *(f"predictions/inner_{v}.npz" for v in train)]
    hashes = {f: sha(p / f) for f in files}
    record = dict(stage=stage, model=b, seed=s, person=h, run=p.name, points=m["support"],
                  epoch=m["selected_epoch"], **{k: vals[k] for k in METRICS},
                  best_val_macro=None, seconds=read(p / "artifacts/runtime.json")["total_seconds"],
                  peak_MiB=m["peak_MiB"], checkpoint=str(p / m["checkpoint"]),
                  sha=m["checkpoint_sha"], metrics_sha=hashes["metrics.json"],
                  prediction_sha=hashes["predictions/test.npz"], source=str(idx), source_line=None)
    if stage == "071":
        ref = prior[slot]
        for k in ("run", "epoch", "sha", "metrics_sha", "prediction_sha"):
            check(record[k] == ref[k], (p, k))
        for k in METRICS:
            if ref[k] is not None:
                same(record[k], ref[k], (p, k))
    evidence = dict(index=str(idx), index_sha=sha(idx), hashes=hashes, errors=errors,
                    variant=variant(b, s), head_parameters=m["head_parameters"])
    return record, evidence, cm, reg


def supplement_old(rows, anchors):
    """Only use 028 predictions if the full set exists. Never mix partial estimates."""
    paths = [Path("runs") / r["run"] / "predictions/test_predictions.npz" for r in rows]
    found = sum(f.is_file() for f in paths)
    info = dict(npz_found=found, point_checks=0, temporal="historical table")
    if found != len(rows):
        return info
    for row, path in zip(rows, paths):
        p = path.parent.parent
        m = read(p / "metrics.json")
        check(m["status"] == "completed" and m["label_fraction"] == 1 and not m["july_used"]
              and (m["run_id"], m["test_athlete"], m["experiment"], m["seed"]) ==
              (row["run"], row["person"], row["model"], row["seed"]), p)
        with np.load(path, allow_pickle=False) as z:
            y, pred = z["labels"].ravel(), z["predictions"].ravel()
        ref = anchors[row["person"], "eval"]["ground_truth"]
        check(np.array_equal(y[y >= 0], ref[ref >= 0]), (p, "ordered valid labels"))
        _, vals = point_scores(y, pred)
        for k, v in vals.items():
            if row[k] is not None:
                same(row[k], v, (p, k))
        row.update({k: vals[k] for k in PHASES}, metrics_sha=sha(p / "metrics.json"), prediction_sha=sha(path))
        if (p / "checkpoints/last.pt").is_file():
            row["sha"] = sha(p / "checkpoints/last.pt")
        info["point_checks"] += 1
    return info


def audit_nested(folders, prior):
    with Path("experiments/experiment_registry.csv").open() as stream:
        registry = defaultdict(list)
        for r in csv.DictReader(stream):
            registry[r["run_id"]].append(r)
    runs, fits, anchors, evidence, cache_info = [], {}, {}, {}, {}
    confusion, new, models = [], [], []
    shared = {}
    for stage, folder in folders.items():
        cache = inspect_cache(folder, STAGES[stage], anchors)
        check(shared.setdefault("manifest", cache["manifest"]) == cache["manifest"], stage)
        for src in ("src/main/phase_loso/nested.py", "src/main/other_pretrained_imu/head.py",
                    "src/main/other_pretrained_imu/run.py", "src/main/limu_shallow/preprocess.py",
                    "src/main/limu_shallow/encoders.py"):
            check(shared.setdefault(src, cache["_lock"][src]) == cache["_lock"][src], (stage, src))
        cache_info[stage] = dict(folder=str(folder), archive_sha=cache["_sha"], plan=cache["plan"],
                                 variants=len(cache["files"]) // 8, dims=cache["_dims"],
                                 locked_sources_sha=sha(folder / "locked_sources.json"))
        models.extend(STAGES[stage])
        for slot in product(STAGES[stage], SEEDS, SUPPORT):
            idx = folder / ("{}_{}_{}.json".format(*slot))
            rec, ev, cm, reg = verify_run(stage, slot, idx, cache, anchors, registry, fits, prior)
            check(rec["run"] not in evidence, rec["run"])
            runs.append(rec)
            evidence[rec["run"]] = ev
            if stage == "076":
                new.append(reg)
            for i, counts in enumerate(cm):
                confusion.append(dict(stage=stage, model=slot[0], seed=slot[1], person=slot[2],
                                      run=rec["run"], actual=i, phase=PHASES[i],
                                      **{f"predicted_{j}": int(n) for j, n in enumerate(counts)}))
    crosscheck(fits, models)
    fit_rows = []
    for (b, s, h, label), f in fits.items():
        fit_rows.append(dict(model=b, seed=s, person=h, fit=label, train="|".join(f["train"]),
                             epochs=f["epochs"], best_epoch=f["best_epoch"], best_macro=f["best_macro"],
                             initial=f["initial"], orders_sha=digest(json.dumps(f["orders"])),
                             class_weights=json.dumps(f["weights"]), checkpoint=f["checkpoint"], sha=f["sha"]))
    info = dict(archives=cache_info, shared_sha256=shared, evidence=evidence,
                errors_max={k: max(v["errors"][k] for v in evidence.values())
                            for k in next(iter(evidence.values()))["errors"]})
    return runs, anchors, info, fit_rows, confusion, new


def aggregate(rows):
    lookup = {(r["model"], r["seed"], r["person"]): r for r in rows}
    expected = {(m, s, h) for models in STAGES.values() for m, s, h in product(models, SEEDS, SUPPORT)}
    check(set(lookup) == expected and len(rows) == len(expected) == len({r["run"] for r in rows}),
          "incomplete or duplicate results")
    seed_rows, summary = [], []
    for stage, models in STAGES.items():
        for model in models:
            group = []
            for seed in SEEDS:
                folds = [lookup[model, seed, h] for h in SUPPORT]
                check(all(r["stage"] == stage for r in folds), model)
                group.append(dict(stage=stage, experiment=model, seed=seed,
                                  **{k: stat(folds, k, mean) for k in METRICS}))
            seed_rows.extend(group)
            summary.append(dict(stage=stage, experiment=model, seeds=len(SEEDS), folds=len(SUPPORT),
                                **{f"{k}_{suffix}": stat(group, k, fn) for k in METRICS
                                   for suffix, fn in (("mean", mean), ("sd", stdev))}))
    pairs, seed_pairs, contrasts = [], [], []
    for left, right, interpretation in CONTRASTS:
        per_seed = []
        for seed in SEEDS:
            folds = []
            for h in SUPPORT:
                l, r = lookup[left, seed, h], lookup[right, seed, h]
                check(l["points"] == r["points"] == SUPPORT[h], (left, right, seed, h))
                delta = {k: l[k] - r[k] if l[k] is not None and r[k] is not None else None for k in STATS}
                folds.append(dict(left=left, right=right, seed=seed, person=h, **delta))
            pairs.extend(folds)
            per_seed.append(dict(left=left, right=right, seed=seed,
                                 **{k: stat(folds, k, mean) for k in STATS}))
        seed_pairs.extend(per_seed)
        contrasts.append(dict(left=left, right=right, interpretation=interpretation,
                              **{f"{k}_{suffix}": stat(per_seed, k, fn) for k in STATS
                                 for suffix, fn in (("pp", mean), ("sd_pp", stdev))},
                              positive_macro_seeds=sum(r["macro"] > 0 for r in per_seed)))
    return dict(per_run_results=rows, aggregate_results=seed_rows, summary=summary,
                paired=pairs, paired_per_seed=seed_pairs, contrasts_pp=contrasts)


def report(folder, target):
    if not __debug__:
        raise RuntimeError("Use Python without -O so the historical recount checks remain active.")
    old = history.records()
    _, previous = history.summarize(old)
    prior = {(r["model"], r["seed"], r["person"]): r for r in old if r["stage"] == "071"}
    old = [r for r in old if r["stage"] == "028"]
    runs, anchors, audit, fits, confusion, new = audit_nested({"071": PRIOR, "076": folder}, prior)
    old_info = supplement_old(old, anchors)
    tables = aggregate(old + runs)
    by_id = {r["experiment"]: r for r in tables["summary"]}
    for r in previous:
        for k in METRICS:
            for suffix in ("mean", "sd"):
                field = f"{k}_{suffix}"
                if r[field] is not None:
                    same(by_id[r["experiment"]][field], r[field], (r["experiment"], field))
    tables.update(fits=fits, confusion=confusion, new_registry=new)
    data = {name + ".csv": table(rows) for name, rows in tables.items()}
    audit.update(
        status="passed", split="test", stages=STAGES, legacy_028=old_info,
        checks=dict(outer_runs=len(old) + len(runs), new_runs=len(new), audited_071_076_runs=len(runs),
                    audited_071_076_fits=len(fits), matched_points_per_seed=sum(SUPPORT.values()),
                    matched_initialization=PEERS, shared_order_prefix_and_class_weights=True,
                    one_outer_test_after_refit_lock=True, equal_windows_labels_and_timestamps=True),
        phases=dict(enumerate(PHASES)), ignore=-100,
        aggregation="Equal weight across four folds within seed, then mean and sample SD across 42,43,44.",
        units="Scores in percent except matched_mae_ms. Contrasts left minus right in percentage points. fits.best_macro in [0,1].",
        notes=[
            "Prediction, trace, cache, initialization, sample order, class weights and lock checks cover 071/076.",
            "Macro-F1, point scores, segment F1@25 and boundary F1@200 ms were independently recounted for 071/076.",
            "028 full-label temporal scores are historical. Per-phase F1 is added only if all 36 prediction files exist.",
            "028 E2 vs APRETRAIN is the historical SLIP pair. S12 is a separate replication. Do not pool seeds.",
            "E0 is a 100 Hz six-axis supervised RawImuTCN. H0 and L0 have no encoder and use the common token head.",
            "S4, S8, S12 and L3 were selected on this cohort. Use exploratory interpretations. Blanks mean unavailable.",
        ],
        history_sources_sha256=history.INPUTS,
        scripts_sha256={p.name: sha(p) for p in (
            Path(__file__), Path(history.__file__),
            *(Path(__file__).with_name(f) for f in
              ("report_other_pretrained_imu_pilot.py", "report_phase_comparison.py", "report_slip_scan.py")))},
        output_sha256={name: digest(text) for name, text in data.items()},
    )
    data["audit.json"] = json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    target.mkdir(exist_ok=True, parents=True)
    for name, text in data.items():
        p = target / name
        check(not p.exists() or p.read_bytes() == text.encode("utf-8"), f"refusing to replace {p}")
    for name, text in data.items():
        if not (target / name).exists():
            with (target / name).open("xb") as stream:
                stream.write(text.encode("utf-8"))
    print("PASS", audit["checks"], old_info, audit["errors_max"])
    for r in tables["summary"]:
        print(r["stage"], r["experiment"],
              *(f"{k}={r[k + '_mean']:.2f} ± {r[k + '_sd']:.2f}"
                for k in ("macro", "accuracy", "seg25", "boundary200")))
    for r in tables["contrasts_pp"][:3]:
        print(r["left"], "-", r["right"], *(f"{k}={r[k + '_pp']:+.2f} pp"
              for k in ("macro", "seg25", "boundary200")))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    args.add_argument("target", type=Path, nargs="?", default=TARGET)
    parsed = args.parse_args()
    report(parsed.folder, parsed.target)
    if parsed.folder == FOLDER and parsed.target == TARGET:
        from oxford_tables_20261221 import write_tables
        write_tables()
