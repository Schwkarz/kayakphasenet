"""One seed and one method per process, separate run per held-out subject."""
import sys, datetime, traceback, contextlib, time, shlex, importlib.metadata, fcntl
from pathlib import Path

sys.path[:0] = ["src/main/phase_loso", "scripts/plot"]
from nested import *
from plot_phase_loso import draw


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))


def execute(folder, branch, seed, h, env, pre, plan, source, controller):
    before = time.perf_counter()
    usage = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            env["gpu"],
            "--query-gpu=utilization.gpu,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    assert int(usage.split(",")[-1]) > 3000 and shutil.disk_usage(".").free > 5e9
    slug = dict(zip("甲乙丙丁", ["p01", "p02", "p03", "p04"]))[h]
    out = Path("runs") / (
        now().strftime("%Y%m%d_%H%M%S_%f")
        + f"_phaseloso_{branch}_test{slug}_seed{seed}"
    )
    print("start", out, usage, flush=True)
    out.mkdir()
    for sub in ["checkpoints", "artifacts", "predictions", "figures"]:
        (out / sub).mkdir()
    status = "failed"
    commit = "NO_COMMIT"
    note = f"nested LOSO held out {h}, median of three inner best epochs"
    val = test = ""
    with (out / "train.log").open("x", buffering=1) as log, contextlib.redirect_stdout(
        log
    ), contextlib.redirect_stderr(log):
        try:
            c = dict(
                plan,
                branch=branch,
                seed=seed,
                test=h,
                train=[p for p in plan["subjects"] if p != h],
                feature_archive=str(folder / "features.json"),
                feature_archive_sha=sha(folder / "features.json"),
                head_spec=cfg["head"],
                slip=cfg["slip"],
                limu=yaml.safe_load(
                    Path("configs/limu_shallow/protocol.yaml").read_text()
                )["limu"],
                protocol_sha=pre["plan"],
            )
            dump(out / "config.yaml", c)
            keys = [
                "CUDA_VISIBLE_DEVICES",
                "TZ",
                "PYTHONHASHSEED",
                "CUBLAS_WORKSPACE_CONFIG",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "PYTHONDONTWRITEBYTECODE",
            ]
            cmd = shlex.join(
                [k + "=" + os.environ[k] for k in keys]
                + [sys.executable, "-u", *sys.argv]
            )
            (out / "command.txt").write_text(cmd + "\n")
            commit = (
                subprocess.run(
                    ["git", "rev-parse", "--verify", "HEAD"],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                or "NO_COMMIT"
            )
            (out / "git_commit.txt").write_text(
                commit
                + "\n"
                + subprocess.check_output(
                    ["git", "status", "--short", "--branch"], text=True
                )
            )
            dump(
                out / "environment.txt",
                dict(
                    env,
                    run_start_gpu=usage,
                    precision=c["precision"],
                    versions={
                        k: importlib.metadata.version(k)
                        for k in [
                            "numpy",
                            "scipy",
                            "scikit-learn",
                            "matplotlib",
                            "pyyaml",
                        ]
                    },
                ),
            )
            for p, d in source.items():
                dst = out / "artifacts/source" / p
                dst.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(p, dst)
                assert sha(dst) == d
            dump(out / "artifacts/source_sha256.json", source)
            fold = Fold(out, c, pre["files"])
            controller[0] = fold
            try:
                m = fold.run()
            finally:
                controller[0] = None
            assert (
                len(list(csv.DictReader((out / "metrics.csv").open())))
                == sum(q["epochs"] for q in m["inner"]) + m["selected_epoch"]
            )
            assert all(
                (out / v).stat().st_size > 0
                for v in [
                    "metrics.json",
                    "predictions/test.npz",
                    "checkpoints/last.pt",
                    "checkpoints/best_val.pt",
                ]
            )
            draw(out)
            val = statistics.mean(q["best_macro"] for q in m["inner"])
            test = m["macro_f1"]
            (out / "summary.md").write_text(
                f"""# {out.name}

Completed nested cross-athlete comparison. {c['dataset']}, 100% August labels, seed {seed}. {c['methods'][branch]} versus the paired S12 reference. Frozen features and the shared TCN head. AdamW 0.001, batch 16, cosine 60, patience 10, deterministic GPU FP32.
Train {c['train']}. Three inner validation best epochs {[q['best_epoch'] for q in m['inner']]} with mean selected Macro-F1 {val:.8f}. checkpoints/best_val.pt is the strongest inner checkpoint.
Refit for {m['selected_epoch']} epochs. Only checkpoints/last.pt scored held-out {h}, Macro-F1 {test:.8f}. No training anomaly. See artifacts/refit_lock.json for the pre-test hash.
Report all paired runs with equal athlete weights. This cohort was used for method development. A single fold cannot establish superiority.
"""
            )
            status = "completed"
        except BaseException as e:
            traceback.print_exc()
            note = type(e).__name__ + " " + str(e)[:200]
            (out / "summary.md").write_text(
                "Failed. Retain logs and checkpoints. See metrics.csv for last step. "
                + str(list((out / "checkpoints").iterdir()))
                + "\n"
                + traceback.format_exc()
            )
            raise
        finally:
            with open("experiments/experiment_registry.csv", "a", newline="") as r:
                fcntl.flock(r, fcntl.LOCK_EX)
                csv.writer(r).writerow(
                    [
                        out.name,
                        now().date(),
                        "phase_nested_loso",
                        plan["dataset"],
                        branch,
                        seed,
                        commit,
                        status,
                        val,
                        test,
                        str(out / "checkpoints/last.pt")
                        if (out / "checkpoints/last.pt").exists()
                        else "",
                        note,
                    ]
                )
                r.flush()
            dump(
                out / "artifacts/runtime.json",
                dict(total_seconds=time.perf_counter() - before),
            )
    dump(folder / f"{branch}_{seed}_{h}.json", dict(run=str(out)))
    print("completed", out, flush=True)


if __name__ == "__main__":
    folder, branch, seed = sys.argv[1:4]
    seed = int(seed)
    folder = Path(folder)
    planpath = Path("configs/phase_loso/protocol.yaml")
    plan = yaml.safe_load(planpath.read_text())
    assert (
        branch in plan["methods"]
        and seed in plan["seeds"]
        and str(seed) == os.environ["PYTHONHASHSEED"]
    )
    assert all(
        plan[k] == cfg[k]
        for k in [
            "dataset",
            "manifest_sha256",
            "batch",
            "clip",
            "epochs",
            "patience",
            "lr",
            "weight_decay",
            "augmentation",
        ]
    )
    pre = read(folder / "features.json")
    assert (
        pre["status"] == "passed"
        and pre["plan"] == sha(planpath)
        and pre["manifest"] == sha(MF)
    )
    assert all(sha(p) == d for p, d in pre["sources"].items())
    files = list(pre["sources"]) + [
        "src/main/phase_loso/nested.py",
        "scripts/train/phase_loso.sh",
        "scripts/plot/plot_phase_loso.py",
        "scripts/train/launch_phase_loso.py",
        "scripts/aggregate/report_phase_comparison.py",
    ]
    source = {p: sha(p) for p in files}
    assert source == read(folder / "locked_sources.json")
    env = device()
    controller = [None]

    def guard(event, args):
        if controller[0] is not None:
            controller[0].guard(event, args)

    sys.addaudithook(guard)
    for h in sys.argv[4:] or plan["subjects"]:
        assert h in plan["subjects"]
        assert not (folder / f"{branch}_{seed}_{h}.json").exists()
        execute(folder, branch, seed, h, env, pre, plan, source, controller)
