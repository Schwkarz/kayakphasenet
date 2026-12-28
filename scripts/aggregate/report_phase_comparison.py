"""Matched development replication and nested athlete-holdout tables. No model access."""
import csv, json, sys, statistics as stats, itertools, hashlib
from pathlib import Path
import numpy as np
from report_other_pretrained_imu_pilot import recount
from report_slip_scan import sha, read, save, write


def score(m):
    t = m["temporal"]
    d = dict(
        macro=100 * m["macro_f1"],
        accuracy=100 * m["accuracy"],
        balanced=100 * m["balanced_accuracy"],
    )
    d.update({k: 100 * v["f1"] for k, v in m["per_class"].items()})
    for k in (10, 25, 50):
        d[f"seg{k}"] = t["segmental"][f"f1_at_{k}"]["f1"]
        d[f"mstcn{k}"] = t["ms_tcn"][str(k / 100)]["f1"]
    for k in (100, 200, 400):
        d[f"boundary{k}"] = t["boundary"][f"at_{k}ms"]["f1"]
    d.update(
        edit=t["edit_score"],
        illegal_pct=100 * t["structure"]["illegal_transition_rate"],
        matched_mae_ms=t["boundary"]["at_200ms"]["matched_mae_ms"],
    )
    assert np.isfinite(list(d.values())).all()
    return d


def report(batch, target, outer):
    refs = read(Path("configs/phase_seeds/protocol.json"))["references"]
    seeds = [42, 43, 44]
    people = list("甲乙丙丁") if outer else ["丁"]
    keys = list(itertools.product(refs, seeds, people))
    index = {}
    required = []
    for b, s, h in keys:
        path = batch / (f"{b}_{s}_{h}.json" if outer else f"{b}_{s}.json")
        p = Path(refs[b]["run"] if not outer and s == 42 else read(path)["run"])
        index[b, s, h] = p
        if outer or s != 42:
            required.append(p.name)
    assert len(set(index.values())) == len(keys)
    new = []
    registry = list(csv.DictReader(open("experiments/experiment_registry.csv")))
    stats_by_run = {}
    anchors = {}
    evidence = {}
    allrows = []
    histories = []
    perclass = []
    confusion = []
    split = "test" if outer else "validation"
    for (b, s, h), p in index.items():
        m = read(p / "metrics.json")
        c = read(p / "config.yaml")
        a = read(p / "artifacts/audit.json")
        assert (
            a["status"] == "passed"
            and m["branch"] == c["branch"] == b
            and m["seed"] == c["seed"] == s
            and m["run_id"] == p.name
        )
        check = p / m["checkpoint"]
        assert m["checkpoint_sha"] == sha(check)
        (r,) = [r for r in registry if r["run_id"] == p.name]
        assert (
            r["status"] == "completed"
            and abs(
                float(r["test_metric" if outer else "best_val_metric"]) - m["macro_f1"]
            )
            < 1e-12
        )
        if p.name in required:
            new.append(r)
        pred = p / "predictions" / (split + ".npz")
        with np.load(pred) as z:
            assert (
                str(z["subject_id"]) == h
                and str(z["run_id"]) == p.name
                and str(z["split"]) == split
            )
            labels = [
                "session_id",
                "sample_index",
                "timestamp_ms",
                "ground_truth",
                "valid",
                "segment",
            ]
            if h not in anchors:
                anchors[h] = {k: z[k] for k in labels}
            assert all(np.array_equal(v, z[k]) for k, v in anchors[h].items())
            assert (
                np.array_equal(z["valid"], z["ground_truth"] >= 0)
                and int(z["valid"].sum()) == m["support"]
            )
            assert np.unique(z["sample_index"]).size == z["sample_index"].size
            assert np.allclose(z["probability"].sum(-1), 1, atol=1e-6)
            err = recount(z, m)
        if outer:
            assert m["test"] == h and set(m["train"]) == set(people) - {h}
            assert sorted(f["validation"] for f in m["inner"]) == sorted(m["train"])
            assert all(
                set(f["train"]) == set(m["train"]) - {f["validation"]}
                for f in m["inner"]
            )
            assert (
                stats.median(f["best_epoch"] for f in m["inner"]) == m["selected_epoch"]
            )
            assert m["checkpoint"] == "checkpoints/last.pt" and a["test_after_lock"]
        else:
            assert a["probability_max_error"] == 0 and not r["test_metric"]
            assert c["train"] == ["乙", "丙"] and c["validation"] == "丁"
            assert read(p / "artifacts/inputs.json") == read(
                Path(refs[b]["run"]) / "artifacts/inputs.json"
            )
        for row in csv.DictReader((p / "metrics.csv").open()):
            histories.append(dict(run=p.name, **row))
        vals = score(m)
        stats_by_run[b, s, h] = vals
        data = dict(model=b, seed=s, person=h, run=p.name)
        for k, v in m["per_class"].items():
            perclass.append(dict(**data, phase=k, **v))
        for j, v in enumerate(m["confusion_matrix"]):
            confusion.append(
                dict(**data, actual=j, **{f"predicted_{i}": n for i, n in enumerate(v)})
            )
        allrows.append(
            dict(
                **data,
                points=m["support"],
                epoch=m["selected_epoch" if outer else "best_epoch"],
                **vals,
                peak_MiB=m["peak_MiB"],
                seconds=read(p / "artifacts/runtime.json")["total_seconds"],
                checkpoint=str(check),
                sha=m["checkpoint_sha"],
            )
        )
        evidence[p.name] = dict(
            errors=err,
            hashes={
                str(f.relative_to(p)): sha(f)
                for f in (
                    pred,
                    check,
                    p / "checkpoints/best_val.pt",
                    p / "metrics.json",
                    p / "metrics.csv",
                    p / "artifacts/audit.json",
                    p / "config.yaml",
                )
            },
        )
    for s, h in itertools.product(seeds, people):
        group = [read(index[b, s, h] / "metrics.json") for b in refs]
        assert len({m["initial"] for m in group[:3]}) == 1
        longest = max(group, key=lambda m: len(m["orders"]))["orders"]
        assert all(
            m["orders"] == longest[: len(m["orders"])]
            and m["weights"] == group[0]["weights"]
            for m in group
        )
    for b in refs:
        assert (
            len(
                {
                    read(index[b, s, people[0]] / "metrics.json")["initial"]
                    for s in seeds
                }
            )
            == 3
        )

    def average(records):
        return {k: stats.mean(r[k] for r in records) for k in vals}

    def summarize(records):
        result = {}
        for k in vals:
            result[k + "_mean"] = stats.mean(r[k] for r in records)
            result[k + "_sd"] = stats.stdev(r[k] for r in records)
        return result

    seedrows = []
    agg = []
    personrows = []
    paired = []
    for b, base in [(b, None) for b in refs] + [
        ("S4", "S12"),
        ("S8", "S12"),
        ("L3", "S12"),
        ("S4", "L3"),
        ("S8", "L3"),
        ("S8", "S4"),
    ]:
        name = b if not base else b + "-" + base

        def unit(s, h):
            return {
                k: stats_by_run[b, s, h][k]
                - (stats_by_run[base, s, h][k] if base else 0.0)
                for k in vals
            }

        perseed = [average([unit(s, h) for h in people]) for s in seeds]
        perperson = [average([unit(s, h) for s in seeds]) for h in people]
        for s, z in zip(seeds, perseed):
            seedrows.append(dict(experiment=name, seed=s, **z))
        for h, z in zip(people, perperson):
            personrows.append(dict(experiment=name, person=h, **z))
        if base:
            for s, h in itertools.product(seeds, people):
                paired.append(dict(experiment=name, seed=s, person=h, **unit(s, h)))
        agg.append(
            dict(
                experiment=name,
                **summarize(perseed),
                positive_people=sum(r["macro"] > 0 for r in perperson) if base else "",
                positive_pairs=sum(
                    unit(s, h)["macro"] > 0 for s, h in itertools.product(seeds, people)
                )
                if base
                else "",
            )
        )
    target.mkdir(parents=True)
    for name, rows in [
        ("per_run_results", allrows),
        ("aggregate_results", seedrows),
        ("summary", agg),
        ("by_subject", personrows),
        ("paired", paired),
        ("classes", perclass),
        ("confusion", confusion),
        ("history", histories),
        ("new_registry", new),
    ]:
        write(target / (name + ".csv"), rows)
    save(
        target / "audit.json",
        dict(
            status="passed",
            split=split,
            persons=people,
            errors_max=max(max(e["errors"].values()) for e in evidence.values()),
            evidence=evidence,
        ),
    )
    for r in agg:
        print(
            *[
                r[k]
                for k in [
                    "experiment",
                    "macro_mean",
                    "macro_sd",
                    "seg25_mean",
                    "boundary200_mean",
                    "positive_people",
                    "positive_pairs",
                ]
            ]
        )


if __name__ == "__main__":
    assert sys.argv[3] in ["outer", "development"]
    report(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "outer")
