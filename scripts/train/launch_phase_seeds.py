"""Serial validation-only pilot. Never call the historical all-person launcher."""
import sys, datetime, traceback, csv, contextlib, shlex, time, importlib.metadata
from pathlib import Path

sys.path[:0] = [
    "src/main/phase_seeds",
    "src/main/slip_depth",
    "src/main/other_pretrained_imu",
    "scripts/plot",
]
from protocol import *
from inputs import guard
from seed_fit import fit
from audit_phase_seeds import audit
from plot_phase_seed import draw


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))


def execute(branch, preflight, rows, opened):
    time.sleep(1)
    hw = device()
    started = time.perf_counter()
    source = sources()
    assert source == preflight["sources"]
    for path in [
        "scripts/train/launch_phase_seeds.py",
        "scripts/eval/audit_phase_seeds.py",
        "src/main/phase_seeds/inputs.py",
        "scripts/train/phase_seeds.sh",
        "src/main/phase_seeds/seed_fit.py",
        "scripts/plot/plot_phase_seed.py",
        "configs/phase_seeds/protocol.json",
    ]:
        source[path] = sha(path)

    out = Path("runs") / (
        now().strftime("%Y%m%d_%H%M%S_%f")
        + "_phaseseed_"
        + branch
        + "_trainp02hu_valp04_seed"
        + str(cfg["seed"])
        + ""
    )
    out.mkdir()
    print("starting", out, flush=True)
    for sub in ["checkpoints", "predictions", "artifacts", "figures"]:
        (out / sub).mkdir()
    commit = "NO_COMMIT"
    status = "failed"
    score = ""
    notes = "Four candidate validation only, Chen/Hu to Li"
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
            prior = read(Path(cfg["feature_reference"]) / "metrics.json")
            assert m["initial"] != prior["initial"] and m["weights"] == prior["weights"]
            assert m["orders"][0] != prior["orders"][0]
            draw(out)
            score = m["macro_f1"]
            summary = f"""# {out.name}

{cfg['branches'][branch]} with shared E2 TCN. Four candidate frozen depth ablation. {cfg['dataset']}, Chen and Hu train, Li validation only. No outer evaluation.
Seed {cfg["seed"]}, 100% labels, GPU FP32, AdamW 0.001, weight decay 0.0001, cosine 60, patience 10, batch 16.
Best validation Macro-F1 {score:.8f} at epoch {m['best_epoch']} of {m['epochs']}. See checkpoints/best_val.pt and checkpoints/last.pt.
Restore and replay passed. Delta vs same method seed 42 {100*(score-prior['macro_f1']):+.4f} pp. Report all three seeds together. No test conclusion.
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
                        "phase_seed_replication",
                        cfg["dataset"],
                        branch,
                        cfg["seed"],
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
    folder, branch, seed = sys.argv[1:]
    seed = int(seed)
    plan = read("configs/phase_seeds/protocol.json")
    assert seed in (43, 44) and int(os.environ["PYTHONHASHSEED"]) == seed
    ref = plan["references"][branch]
    root = Path(ref["run"])
    assert all(sha(root / k) == v for k, v in ref["hashes"].items())
    assert read(root / "artifacts/audit.json")["status"] == "passed"
    orig = read(root / "config.yaml")
    assert orig["seed"] == 42 and orig["branch"] == branch
    for f in ["head.py", "run.py", "preprocess.py"]:
        path = Path("src/main/other_pretrained_imu") / f
        assert sha(path) == sha(root / "artifacts/source" / path)
    cfg.clear()
    cfg.update(
        orig,
        seed=seed,
        feature_reference=str(root),
        scope=plan["scope"],
        decision=plan["summary"],
        interpretation="replication only",
    )
    rows = metadata()
    report = dict(
        status="passed",
        cache=str(root / "artifacts"),
        sources=sources(),
        reference=ref,
        seed=seed,
    )
    opened = []
    guard(rows, opened)
    result = execute(branch, report, rows, opened)
    dump(Path(folder) / f"{branch}_{seed}.json", dict(run=result))
