"""Serial validation-only pilot. Never call the historical all-person launcher."""
import sys, datetime, traceback, csv, contextlib, shlex, time, importlib.metadata
from pathlib import Path

sys.path[:0] = [
    "src/main/slip_depth/fit",
    "src/main/slip_depth",
    "src/main/other_pretrained_imu",
    "scripts/plot",
]
from protocol import *
from inputs import guard
from run import fit
from audit_slip_depth import audit
from plot_other_pretrained_imu import draw


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))


def execute(branch, preflight, rows, opened):
    time.sleep(1)
    hw = device()
    started = time.perf_counter()
    source = sources()
    assert source == preflight["sources"]
    for path in [
        "scripts/train/launch_slip_depth.py",
        "scripts/eval/audit_slip_depth.py",
        "src/main/slip_depth/fit/inputs.py",
        "scripts/train/scan_slip_depth.sh",
    ]:
        source[path] = sha(path)

    out = Path("runs") / (
        now().strftime("%Y%m%d_%H%M%S_%f")
        + "_slipdepth_"
        + branch
        + "_trainp02hu_valp04_seed42"
    )
    out.mkdir()
    print("starting", out, flush=True)
    for sub in ["checkpoints", "predictions", "artifacts", "figures"]:
        (out / sub).mkdir()
    commit = "NO_COMMIT"
    status = "failed"
    score = ""
    notes = "S0-S12 validation only, Chen/Hu to Li"
    with (out / "train.log").open("w", buffering=1) as log, contextlib.redirect_stdout(
        log
    ), contextlib.redirect_stderr(log):
        try:
            dump(out / "config.yaml", dict(cfg, branch=branch))
            cmd = " ".join(
                k + "=" + os.environ[k]
                for k in [
                    "TZ",
                    "CUDA_VISIBLE_DEVICES",
                    "PYTHONHASHSEED",
                    "CUBLAS_WORKSPACE_CONFIG",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "PYTHONDONTWRITEBYTECODE",
                ]
            )
            (out / "command.txt").write_text(
                cmd + " " + shlex.join([sys.executable, "-u", *sys.argv]) + "\n"
            )
            git = subprocess.check_output(
                ["git", "status", "--short", "--branch"], text=True
            )
            commit = (
                subprocess.run(
                    ["git", "rev-parse", "--verify", "HEAD"],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                or "NO_COMMIT"
            )
            (out / "git_commit.txt").write_text(commit + "\n" + git)
            dump(
                out / "environment.txt",
                dict(
                    hw,
                    versions={
                        p: importlib.metadata.version(p)
                        for p in (
                            "numpy",
                            "scipy",
                            "scikit-learn",
                            "matplotlib",
                            "pyyaml",
                        )
                    },
                    precision=cfg["precision"],
                ),
            )
            dump(out / "artifacts/preflight.json", preflight)
            for f, h in source.items():
                dst = out / "artifacts/source" / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dst)
                assert sha(dst) == h
            dump(out / "artifacts/source_sha256.json", source)
            opened.clear()
            m = fit(out, branch, rows)
            dump(out / "artifacts/opens.json", opened)
            check = audit(out)
            dump(out / "artifacts/audit.json", check)
            prior = read(BASE / "metrics.json")
            assert m["initial"] == prior["initial"] and m["weights"] == prior["weights"]
            common = min(len(m["orders"]), len(prior["orders"]))
            assert m["orders"][:common] == prior["orders"][:common]
            draw(out)
            score = m["macro_f1"]
            summary = f"""# {out.name}

{cfg['branches'][branch]} with shared E2 TCN. S0-S12 frozen depth ablation. {cfg['dataset']}, Chen and Hu train, Li validation only. No outer evaluation.
Seed 42, 100% labels, GPU FP32, AdamW 0.001, weight decay 0.0001, cosine 60, patience 10, batch 16.
Best validation Macro-F1 {score:.8f} at epoch {m['best_epoch']} of {m['epochs']}. See checkpoints/best_val.pt and checkpoints/last.pt.
Restore and replay passed. Delta vs cached B1 {100*(score-prior['macro_f1']):+.4f} pp. Use the full scan to choose candidates for seed replication. No test conclusion.
"""
            (out / "summary.md").write_text(summary)
            status = "completed"
        except BaseException as e:
            traceback.print_exc()
            notes = str(e) or type(e).__name__
            (out / "summary.md").write_text(
                "Failed. See train.log and metrics.csv for last step. Checkpoints present "
                + str(list((out / "checkpoints").iterdir()))
                + "\n"
                + traceback.format_exc()
            )
            raise
        finally:
            with open("experiments/experiment_registry.csv", "a", newline="") as f:
                csv.writer(f).writerow(
                    [
                        out.name,
                        now().date(),
                        "slip_depth_scan",
                        cfg["dataset"],
                        branch,
                        42,
                        commit,
                        status,
                        score,
                        "",
                        str(out / "checkpoints/best_val.pt")
                        if (out / "checkpoints/best_val.pt").exists()
                        else "",
                        notes,
                    ]
                )
    dump(
        out / "artifacts/runtime.json",
        dict(total_seconds=time.perf_counter() - started),
    )
    print("completed", out, score, flush=True)
    return str(out)


if __name__ == "__main__":
    report = read(sys.argv[1])
    assert (
        report["status"] == "passed"
        and report["sources"] == sources()
        and report["allowed"] == ["乙", "丙", "丁"]
    )
    assert set(report["features"]) == set(cfg["branches"])
    assert report["model"]["before"] == report["model"]["after"]
    assert report["comparison"]["丁"]["fixed_head_agreement"] > 0.999
    rows = metadata()
    opened = []
    guard(rows, opened)
    names = sys.argv[2:]
    assert names
    assert len(names) == len(set(names)) and set(names) <= set(cfg["branches"])
    dest = Path(sys.argv[1]).parent / now().strftime(
        "pilot_%H%M%S_%f_" + names[0] + ".json"
    )
    runs = []
    for branch in names:
        runs.append(execute(branch, report, rows, opened))
        dump(dest, runs)
        print(dest, flush=True)
    print(dest, flush=True)
