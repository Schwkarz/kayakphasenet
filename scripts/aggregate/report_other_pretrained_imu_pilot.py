"""Read-only pilot comparison and planning. All F1 columns in percent."""
import argparse, csv, hashlib, json, shutil
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def save(path, item):
    path.write_text(
        json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recount(z, m):
    """Independent check without loading the project metric module or estimators."""
    y, p, t, i, g = [
        z[k].ravel()
        for k in (
            "ground_truth",
            "prediction",
            "timestamp_ms",
            "sample_index",
            "segment",
        )
    ]
    good = np.flatnonzero(y >= 0)
    y, p, t, i, g = (x[good] for x in (y, p, t, i, g))
    assert np.array_equal(z["probability"].argmax(-1), z["prediction"])
    f = [
        2 * ((y == c) & (p == c)).sum() / max(1, (y == c).sum() + (p == c).sum())
        for c in range(4)
    ]
    cuts = (
        np.where(
            (np.diff(i) != 1)
            | (np.diff(g) != 0)
            | (np.diff(t) <= 0)
            | (np.diff(t) > 15)
        )[0]
        + 1
    )
    hits = np.zeros(2, int)
    totals = np.zeros(2, int)
    for part in np.split(np.arange(len(y)), cuts):

        def chunks(x):
            return [
                (x[s[0]], s[0], s[-1] + 1)
                for s in np.split(part, 1 + np.where(np.diff(x[part]))[0])
            ]

        gold, pred = chunks(y), chunks(p)
        totals += np.array([len(gold) + len(pred), len(gold) + len(pred) - 2])
        avail = set(range(len(gold)))
        for lab, a, b in pred:
            iou, j = max(
                (
                    (max(0, min(b, v) - max(a, u)) / (max(b, v) - min(a, u)), j)
                    for j, (tag, u, v) in enumerate(gold)
                    if tag == lab and j in avail
                ),
                default=(0, None),
            )
            if iou >= 0.25:
                hits[0] += 1
                avail.remove(j)
        candidates = [u for _, u, _ in gold[1:]]
        for _, a, _ in pred[1:]:
            choices = [u for u in candidates if (y[u - 1], y[u]) == (p[a - 1], p[a])]
            if choices:
                u = min(choices, key=lambda u: abs(t[u] - t[a]))
                if abs(t[u] - t[a]) <= 200:
                    hits[1] += 1
                    candidates.remove(u)
    segment, boundary = 200 * hits / np.maximum(totals, 1)
    d = dict(
        macro=float(abs(np.mean(f) - m["macro_f1"])),
        segment25_pp=float(abs(segment - m["temporal"]["segmental"]["f1_at_25"]["f1"])),
        boundary200_pp=float(
            abs(boundary - m["temporal"]["boundary"]["at_200ms"]["f1"])
        ),
    )
    assert max(d.values()) < 1e-10
    return d


def paircheck(dirs, metrics):
    checks = {}
    first = dirs["B1"]
    paths = set()
    for b, out in dirs.items():
        m = metrics[b]
        a = read(out / "artifacts/audit.json")
        assert a["status"] == "passed" and m["run_id"] == out.name
        assert m["checkpoint_sha"] == sha(out / m["checkpoint"])
        assert (
            read(out / "artifacts/preflight.json")["sources"]
            == read(first / "artifacts/preflight.json")["sources"]
        )
        with np.load(first / "predictions/validation.npz") as ref, np.load(
            out / "predictions/validation.npz"
        ) as z:
            for k in (
                "subject_id",
                "session_id",
                "sample_index",
                "ground_truth",
                "timestamp_ms",
                "segment",
                "valid",
                "split",
            ):
                assert np.array_equal(z[k], ref[k])
            assert np.allclose(z["probability"].sum(-1), 1)
            a["independent_errors"] = recount(z, m)
        for who in ("p02", "p03", "p04"):
            name = "artifacts/" + who + ".npz"
            with np.load(first / name) as ref, np.load(out / name) as z:
                for k in ("subject", "session", "idx", "y", "t", "seg"):
                    assert np.array_equal(z[k], ref[k])
                assert str(z["key"]) not in paths
                paths.add(str(z["key"]))
        assert (
            m["weights"] == metrics["B1"]["weights"]
            and m["probe"]["restored_next_step_exact"]
        )
        if b in ["L1", "L2"]:
            assert m["encoder"]["before"] == m["encoder"]["after"]
        checks[b] = dict(
            **a,
            opens=sorted(set(read(out / "artifacts/opens.json"))),
            hashes={
                f: sha(out / f)
                for f in (
                    "metrics.json",
                    "metrics.csv",
                    m["checkpoint"],
                    "predictions/validation.npz",
                    "artifacts/inputs.json",
                    "artifacts/preflight.json",
                )
            }
        )
    assert len(set(a["ids_hash"] for a in checks.values())) == 1
    l1, l2 = metrics["L1"], metrics["L2"]
    assert (
        l1["initial"] == l2["initial"]
        and l1["head_parameters"] == l2["head_parameters"]
    )
    assert (
        l1["encoder"]["before"] != l2["encoder"]["before"] == l1["encoder"]["initial"]
    )
    longest = max(metrics.values(), key=lambda m: m["epochs"])["orders"]
    assert all(m["orders"] == longest[: m["epochs"]] for m in metrics.values())
    diff = {}
    for who in ["p02", "p03", "p04"]:
        path = "artifacts/" + who + ".npz"
        with np.load(dirs["L1"] / path) as a, np.load(dirs["L2"] / path) as b:
            diff[who] = float(np.max(np.abs(a["features"] - b["features"])))
            assert diff[who] > 0
    return dict(
        status="passed",
        same_ids_labels_times_segments=True,
        distinct_cache_keys=len(paths),
        paired_init=l1["initial"],
        common_order_epochs=min(l1["epochs"], l2["epochs"]),
        feature_max_differences=diff,
        branches=checks,
    )


def budget(metrics, rows):
    # 36 inner fits and 12 three-person refits per condition.
    # Use full allowed epochs. Scale two-person work by 1.6 for refits.
    costs = {}
    for branch, proxy, epochs in [
        ("L0", "L0", 60),
        ("L1", "L1", 60),
        ("L2", "L2", 60),
        ("B1", "B1", 60),
        ("B2", "B1", 60),
        ("B0", "B1", 80),
    ]:
        m = metrics[proxy]
        tr, ev = m["train_seconds"], m["eval_seconds"]
        other = (
            read(Path("runs") / m["run_id"] / "artifacts/runtime.json")["total_seconds"]
            - m["feature_seconds"]
            - m["epochs"] * (tr + ev)
            - m["final_eval_save_seconds"]
        )
        # Charge repeated cache reads, setup, checkpointing and audit per fit.
        base = dict(
            features_s=48 * 1.6 * m["feature_seconds"],
            inner_train_s=36 * epochs * tr,
            inner_eval_s=36 * epochs * ev,
            refit_train_s=12 * 1.6 * epochs * tr,
            final_eval_s=12 * ev,
            final_metrics_and_save_s=48 * m["final_eval_save_seconds"],
            other_s=48 * max(other, 0),
        )
        costs[branch] = dict(
            **base,
            hours=sum(base.values()) / 3600,
            planned_gib_per_run=5 * rows[proxy]["disk_MiB"] / 1024,
            proxy=proxy,
            epochs=epochs
        )
    for label, branches in [("reuse_B", ["L0", "L1", "L2"]), ("rerun_B", list(costs))]:
        costs[label] = dict(
            fits=48 * len(branches),
            runs=12 * len(branches),
            hours=sum(costs[b]["hours"] for b in branches),
            reserve_hours=1.25 * sum(costs[b]["hours"] for b in branches),
            reserve_gib=12 * sum(costs[b]["planned_gib_per_run"] for b in branches),
        )
    return costs


def report(dirs, target):
    metrics = {k: read(out / "metrics.json") for k, out in dirs.items()}
    assert set(metrics) == {"B1", "L0", "L1", "L2"}
    audit = paircheck(dirs, metrics)
    rows = {}
    for k, m in metrics.items():
        out = dirs[k]
        t = m["temporal"]
        rows[k] = dict(
            branch=k,
            run_id=out.name,
            best_epoch=m["best_epoch"],
            epochs=m["epochs"],
            support=m["support"],
            macro=100 * m["macro_f1"],
            **{
                name: 100 * m["per_class"][name]["f1"]
                for name in ["entry_catch", "pull_drive", "exit_release", "recovery"]
            },
            project_seg25=t["segmental"]["f1_at_25"]["f1"],
            ms_tcn25=t["ms_tcn"]["0.25"]["f1"],
            boundary200=t["boundary"]["at_200ms"]["f1"],
            edit=t["edit_score"],
            head=m["head_parameters"],
            peak_MiB=m["peak_MiB"],
            reserved_MiB=m["reserved_MiB"],
            feature_s=m["feature_seconds"],
            train_s=m["train_seconds"],
            eval_s=m["eval_seconds"],
            best_write_s=m["best_write_seconds"],
            final_eval_save_s=m["final_eval_save_seconds"],
            total_s=read(out / "artifacts/runtime.json")["total_seconds"],
            disk_MiB=sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
            / 2**20
        )
    diff = {
        b: {
            k: rows["L1"][k] - rows[b][k]
            for k in [
                "macro",
                "entry_catch",
                "pull_drive",
                "exit_release",
                "recovery",
                "project_seg25",
                "boundary200",
            ]
        }
        for b in ["L2", "B1", "L0"]
    }
    target.mkdir(parents=True, exist_ok=False)
    save(target / "audit.json", audit)
    save(target / "differences_pp.json", diff)
    save(target / "budget_estimate.json", budget(metrics, rows))
    with (target / "validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows["B1"]))
        writer.writeheader()
        writer.writerows(rows.values())
    shutil.copyfile(__file__, target / "report.py")
    print("PASS", target)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target", type=Path)
    ap.add_argument("schedules", nargs="+", type=Path)
    args = ap.parse_args()
    paths = [Path(p) for f in args.schedules for p in read(f)]
    assert len(paths) == 4
    report({read(p / "metrics.json")["branch"]: p for p in paths}, args.target)
