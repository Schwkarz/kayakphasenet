"""Build validation-only tables from verified runs. Scores in %, deltas in pp."""
import csv, sys, json, hashlib, shutil
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(log, target):
    verification = read(log)
    assert verification["status"] == "passed"
    rows = {}
    tests = verification["diagnostics"]["people"]
    previous = read(
        Path("experiments/other_pretrained_imu/20261218/training_features.json")
    )["records"]
    sensitivity = []
    for b, p in verification["paths"].items():
        out = Path(p)
        for file, h in verification["paired"]["checks"][b]["hashes"].items():
            assert sha(out / file) == h
        m = read(out / "metrics.json")
        t = m["temporal"]
        row = dict(
            branch=b,
            run=out.name,
            seed=m["seed"],
            best=m["best_epoch"],
            epochs=m["epochs"],
            support=m["support"],
            macro=m["macro_f1"] * 100,
        )
        for lab in ["entry_catch", "pull_drive", "exit_release", "recovery"]:
            row[lab] = m["per_class"][lab]["f1"] * 100
        row.update(
            seg25=t["segmental"]["f1_at_25"]["f1"],
            ms_tcn25=t["ms_tcn"]["0.25"]["f1"],
            boundary200=t["boundary"]["at_200ms"]["f1"],
            boundary_mae_ms=t["boundary"]["at_200ms"]["matched_mae_ms"],
            edit=t["edit_score"],
            illegal_pct=t["structure"]["illegal_transition_rate"] * 100,
        )
        row.update(
            peak_MiB=m["peak_MiB"],
            feature_s=m["feature_seconds"],
            epoch_train_s=m["train_seconds"],
            epoch_eval_s=m["eval_seconds"],
            total_s=read(out / "artifacts/runtime.json")["total_seconds"],
            disk_MiB=sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
            / 2**20,
            checkpoint_sha=m["checkpoint_sha"],
        )
        changed = 0
        raw = 0
        for person, n in [("乙", 36800), ("丙", 35600)]:
            z = tests[person].get(b)
            if z:
                rev = z["feature_reversal"]
                assert rev["positions"] == n and z["imu_reversal"]["positions"] == n
                count = rev["changed"]
                rawcount = z["imu_reversal"]["changed"]
                raw += rawcount
            else:
                count = round(
                    n * previous[person]["reverse_features"][b]["changed_fraction"]
                )
                rawcount = None
            changed += count
            sensitivity.append(
                dict(
                    branch=b,
                    person=person,
                    positions=n,
                    changed_features=count,
                    feature_reverse_pct=100 * count / n,
                    changed_imu=rawcount,
                    imu_reverse_pct=(100 * rawcount / n if z else ""),
                    temporal_sd=z["aligned"]["mean_temporal_sd"]
                    if z
                    else previous[person]
                    .get(b, {})
                    .get("aligned", {})
                    .get("mean_temporal_sd", ""),
                )
            )
        row.update(
            feature_reverse_pct=changed / 724, imu_reverse_pct=raw / 724 if z else ""
        )
        rows[b] = row
    assert len(rows) == 8 and {v["support"] for v in rows.values()} == {17600}
    contrasts = []
    for pair in [
        "L3-L4",
        "L5-L6",
        "L3-L5",
        "L4-L6",
        "L3-L0",
        "L3-B1",
        "L5-L0",
        "L5-B1",
        "L3-L1",
        "L5-L1",
        "L4-L2",
        "L6-L2",
    ]:
        a, b = pair.split("-")
        contrasts.append(
            dict(
                pair=pair,
                **{
                    k: rows[a][k] - rows[b][k]
                    for k in (
                        "macro",
                        "entry_catch",
                        "pull_drive",
                        "exit_release",
                        "recovery",
                        "seg25",
                        "boundary200",
                        "feature_reverse_pct",
                    )
                }
            )
        )
    target.mkdir(parents=True, exist_ok=False)
    write(target / "validation.csv", list(rows.values()))
    write(target / "contrasts_pp.csv", contrasts)
    write(target / "sensitivity.csv", sensitivity)
    shutil.copyfile(log, target / "verification.json")
    shutil.copyfile(__file__, target / "report.py")
    print("verified output", target)


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
