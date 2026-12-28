"""Validation-only S0-S12 scan. Fail closed if any layer, match or replay is missing."""
import csv, hashlib, json, sys, shutil
from pathlib import Path
import numpy as np
from report_other_pretrained_imu_pilot import recount


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def write(file, rows):
    with file.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(batch, replay, target):
    pre = read(batch / "preflight.json")
    assert pre["status"] == "passed" and pre["allowed"] == ["乙", "丙", "丁"]
    assert pre["model"]["before"] == pre["model"]["after"]
    depths = [f"S{i}" for i in range(13)]
    evidence = {b: read(replay / (b + ".json")) for b in depths}
    runs = {b: Path(val["path"]) for b, val in evidence.items()}
    assert len(set(runs.values())) == 13
    assert {str(p) for p in runs.values()} == {
        r for s in batch.glob("pilot_*.json") for r in read(s)
    }
    registry = list(csv.DictReader(open("experiments/experiment_registry.csv")))
    prior = read(Path("paper/results/20261218_limu_shallow_pilot/verification.json"))
    refs = {b: Path(prior["paths"][b]) for b in ["B1", "L0", "L3", "L4", "L5"]}
    metrics = {b: read(p / "metrics.json") for b, p in {**refs, **runs}.items()}
    longest = max(metrics.values(), key=lambda x: x["epochs"])["orders"]
    ref = metrics["B1"]
    init = ref["initial"]
    ids = set()
    codes = set()
    keys = set()
    feature_hashes = set()
    checks = {}
    history = []
    sens = []
    rows = []
    deltas = []
    conf = []
    classes = []
    event = np.array(pre["prefix_batch_ms"])
    assert event.shape[1] == 13 and (np.diff(event, axis=1) > 0).all()
    with np.load(refs["B1"] / "predictions/validation.npz") as z:
        anchor = {
            k: z[k]
            for k in (
                "subject_id",
                "session_id",
                "timestamp_ms",
                "sample_index",
                "valid",
                "ground_truth",
                "segment",
                "split",
            )
        }
    for b, p in {**refs, **runs}.items():
        m = metrics[b]
        assert (
            m["run_id"] == p.name
            and m["branch"] == b
            and m["seed"] == 42
            and m["support"] == 17600
        )
        assert m["weights"] == ref["weights"] and m["orders"] == longest[: m["epochs"]]
        with np.load(p / "predictions/validation.npz") as z:
            assert all(np.array_equal(v, z[k]) for k, v in anchor.items())
            err = recount(z, m)
        ids.add(read(p / "artifacts/audit.json")["ids_hash"])
        if b in refs:
            assert all(
                sha(p / k) == h
                for k, h in prior["paired"]["checks"][b]["hashes"].items()
            )
            continue
        i = int(b[1:])
        check = evidence[b]
        assert (
            check["branch"] == b
            and check["status"] == "passed"
            and check["probability_max_error"] == 0
        )
        assert check["independent_errors"] == err
        assert check["script"] == sha(Path("scripts/eval/check_slip_scan.py"))
        assert sha(p / "artifacts/preflight.json") == sha(batch / "preflight.json")
        assert all(sha(p / k) == h for k, h in check["hashes"].items())
        assert (
            m["initial"] == init
            and m["probe"]["restored_next_step_exact"]
            and m["head_parameters"] == ref["head_parameters"]
        )
        assert not list((p / "predictions").glob("*test*"))
        record = [r for r in registry if r["run_id"] == p.name]
        assert (
            len(record) == 1
            and record[0]["status"] == "completed"
            and not record[0]["test_metric"]
        )
        assert abs(float(record[0]["best_val_metric"]) - m["macro_f1"]) < 1e-12
        codes.add(sha(p / "artifacts/source_sha256.json"))
        entries = read(p / "artifacts/inputs.json")
        assert entries == pre["features"][b]
        for item in entries:
            keys.add(item["key"])
            feature_hashes.add(item["feature_file"])
        timing = read(p / "artifacts/runtime.json")
        t = m["temporal"]
        row = dict(
            layer=b,
            depth=i,
            run=p.name,
            seed=42,
            best_epoch=m["best_epoch"],
            epochs=m["epochs"],
            points=m["support"],
            macro=100 * m["macro_f1"],
        )
        for name, stats in m["per_class"].items():
            row[name] = 100 * stats["f1"]
            classes.append(
                dict(
                    layer=b,
                    phase=name,
                    precision_pct=100 * stats["precision"],
                    recall_pct=100 * stats["recall"],
                    f1_pct=100 * stats["f1"],
                    support=stats["support"],
                )
            )
        for ci, values in enumerate(m["confusion_matrix"]):
            conf.append(
                dict(
                    layer=b,
                    actual=ci,
                    **{"predicted_" + str(j): v for j, v in enumerate(values)},
                )
            )
        row.update(
            accuracy=100 * m["accuracy"],
            balanced_acc=100 * m["balanced_accuracy"],
            edit=t["edit_score"],
            illegal_pct=t["structure"]["illegal_transition_rate"] * 100,
            illegal=t["structure"]["illegal_transitions"],
            segments=t["structure"]["predicted_segments"],
        )
        for k in [10, 25, 50]:
            row["seg" + str(k)] = t["segmental"]["f1_at_" + str(k)]["f1"]
            row["mstcn" + str(k)] = t["ms_tcn"][str(k / 100)]["f1"]
        for k in [100, 200, 400]:
            row["boundary" + str(k)] = t["boundary"]["at_" + str(k) + "ms"]["f1"]
        bd = t["boundary"]["at_200ms"]
        row.update(
            mae_matched_ms=bd["matched_mae_ms"],
            boundary_tp=bd["tp"],
            boundary_fp=bd["fp"],
            boundary_fn=bd["fn"],
        )
        changed = positions = 0
        for person, v in check["train"].items():
            sens.append(
                dict(
                    layer=b,
                    person=person,
                    **v,
                    changed_pct=100 * v["changed"] / v["positions"],
                )
            )
            changed += v["changed"]
            positions += v["positions"]
        assert positions == 72400
        row.update(
            changed_pct=100 * changed / positions,
            mean_temporal_sd=sum(
                v["mean_temporal_sd"] * v["positions"] for v in check["train"].values()
            )
            / positions,
            median_prefix_ms_16=float(np.median(event[:, i])),
            cached_read_s=m["feature_seconds"],
            train_s_epoch=m["train_seconds"],
            eval_s_epoch=m["eval_seconds"],
            total_s=timing["total_seconds"],
            peak_MiB=m["peak_MiB"],
            disk_MiB=sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            / 2**20,
            checkpoint_sha=m["checkpoint_sha"],
        )
        for label in ["S12", "L3", "L0"]:
            base = metrics[label]
            deltas.append(
                dict(
                    layer=b,
                    reference=label,
                    macro_pp=100 * (m["macro_f1"] - base["macro_f1"]),
                    **{
                        k: 100 * (v["f1"] - base["per_class"][k]["f1"])
                        for k, v in m["per_class"].items()
                    },
                    seg25_pp=row["seg25"]
                    - base["temporal"]["segmental"]["f1_at_25"]["f1"],
                    boundary200_pp=row["boundary200"]
                    - base["temporal"]["boundary"]["at_200ms"]["f1"],
                )
            )
        with (p / "metrics.csv").open() as f:
            curve = list(csv.DictReader(f))
        assert len(curve) == m["epochs"] and (
            m["epochs"] == 60 or m["epochs"] - m["best_epoch"] == 10
        )
        assert all(
            np.isfinite(float(r[k]))
            for r in curve
            for k in ("macro_f1", "train_loss", "val_loss")
        )
        history.extend(dict(layer=b, **r) for r in curve)
        checks[b] = dict(path=str(p), errors=err, hashes=check["hashes"])
        rows.append(row)
    assert len(ids) == len(codes) == 1 and len(keys) == len(feature_hashes) == 39
    assert (
        metrics["S12"]["best_epoch"] == ref["best_epoch"]
        and evidence["S12"]["vs_b1"]["agreement"] == 1
    )
    summary = dict(
        status="passed",
        matched_points=17600,
        reference_runs={k: str(v) for k, v in refs.items()},
        unique_feature_keys=len(keys),
        common_initial=init,
        matching_orders=True,
        ids_hash=ids.pop(),
        matched_source_hash=codes.pop(),
        layers=checks,
        s12_vs_b1=evidence["S12"]["vs_b1"],
        preflight=sha(batch / "preflight.json"),
        total_run_seconds=sum(r["total_s"] for r in rows),
        total_disk_mib=sum(r["disk_MiB"] for r in rows),
        extraction_seconds=sum(v["seconds"] for v in pre["comparison"].values()),
        extract_peak_MiB=pre["peak_MiB"],
        best_validation=max(rows, key=lambda r: r["macro"])["layer"],
        max_recount_error=max(max(c["errors"].values()) for c in checks.values()),
    )
    target.mkdir(parents=True, exist_ok=False)
    save(target / "audit.json", summary)
    write(target / "validation.csv", rows)
    write(target / "sensitivity.csv", sens)
    write(target / "epochs.csv", history)
    write(target / "differences_pp.csv", deltas)
    write(target / "classes.csv", classes)
    write(target / "confusion.csv", conf)
    write(target / "prefix_ms.csv", [dict(zip(depths, r)) for r in event])
    shutil.copyfile(__file__, target / "report.py")
    print("PASS", summary["best_validation"], target)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
