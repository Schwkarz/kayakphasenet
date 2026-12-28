"""One finite GPU queue, locked by flock. Check for idle GPUs every 600 s while blocked."""
import os, sys, subprocess, time, fcntl, json, hashlib, shlex, shutil, datetime, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
PYTHON = "/mnt/kayak-lab/conda_envs/kayak/bin/python"
assert Path.cwd() == ROOT and sys.prefix == str(Path(PYTHON).parent.parent)
base = Path("experiments/oxford_compare/20261221/gpu_v1")
pilot = base / "pilot"
INTERVAL = 600
PLAN = Path("configs/oxford_compare/protocol.yaml")
os.environ.update(
    TZ="Asia/Shanghai",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONHASHSEED="42",
)
os.environ.pop("PYTHONPATH", None)
time.tzset()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, v):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(p)


def log(*args):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def initialize():
    pilot.mkdir(parents=True, exist_ok=True)
    # Resolve imports and source paths in an isolated interpreter identical to feature extraction.
    cmd = [
        PYTHON,
        "-c",
        'import sys,json;sys.path.insert(0,"src/main/oxford_compare");from features import source_table;print(json.dumps(source_table()))',
    ]
    src = json.loads(
        subprocess.check_output(
            cmd, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="")
        )
    )
    for f in [base, pilot]:
        path = f / "locked_sources.json"
        if not path.exists():
            save(path, src)
        assert read(path) == src
    report = read(base / "p0.json")
    assert (
        report["status"] == "passed"
        and report["plan"] == sha(PLAN)
        and report["checkpoint_sha"]
        == sha("third_party/oxford_harnet5/model_check_point/mtl_5_best.mdl")
    )
    assert shutil.disk_usage(".").free > 12e9
    return src


def scan():
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=30,
    )
    cards = []
    for line in data.splitlines():
        i, model, u, used, free = map(str.strip, line.split(","))
        if "4080" in model and int(u) < 15 and int(used) < 1000 and int(free) > 12000:
            cards.append(i)
    with (base / "gpu_history.log").open("a") as f:
        f.write(datetime.datetime.now().isoformat(timespec="seconds") + "\n" + data)
    return cards


def available(limit):
    while True:
        try:
            candidates = scan()
            if candidates:
                time.sleep(5)
                ready = sorted(set(candidates).intersection(scan()))
                if ready:
                    return ready[:limit]
        except (subprocess.SubprocessError, OSError) as exc:
            log("scan error", str(exc))
        log("waiting for idle 4080, next check in", INTERVAL, "seconds")
        time.sleep(INTERVAL)


def execute(gpu, folder, tag, args, seed=42):
    if gpu not in scan():
        log("lost availability before launch", gpu, tag)
        return False
    assert shutil.disk_usage(".").free > 6e9
    env = dict(os.environ, PYTHONHASHSEED=str(seed), CUDA_VISIBLE_DEVICES=gpu)
    cmd = [PYTHON, "-u", *map(str, args)]
    log("start", gpu, tag)
    with (folder / (tag + ".log")).open("a") as f:
        print(
            "CUDA_VISIBLE_DEVICES=" + gpu,
            "PYTHONHASHSEED=" + str(seed),
            shlex.join(cmd),
            file=f,
            flush=True,
        )
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    log("done", gpu, tag)
    return True


def prepare(folder, mode):
    while not (folder / "features.json").exists():
        gpu = available(1)[0]
        execute(
            gpu,
            folder,
            "features",
            ["src/main/oxford_compare/features.py", folder, mode],
        )
    r = read(folder / "features.json")
    assert (
        r["status"] == "passed"
        and r["pilot"] == (mode == "pilot")
        and r["sources"] == read(folder / "locked_sources.json")
    )


def pilotgate():
    import numpy as np

    records = {}
    indices = None
    for b in ["H0", "H1", "H2"]:
        index = pilot / f"{b}_42_pilot.json"
        while not index.exists():
            gpu = available(1)[0]
            execute(
                gpu, pilot, b, ["scripts/train/launch_oxford.py", pilot, b, 42, "甲"]
            )
        run = Path(read(index)["run"])
        m = read(run / "metrics.json")
        assert (
            m["branch"] == b
            and m["validation"] == "丁"
            and m["train"] == ["乙", "丙"]
            and m["seed"] == 42
        )
        assert read(run / "artifacts/audit.json")["test_calls"] == 0
        assert (
            sha(run / "checkpoints/best_val.pt") == m["checkpoint_sha"]
            and (run / "checkpoints/last.pt").is_file()
        )
        with np.load(run / "predictions/inner_丁.npz") as z:
            fields = [
                "sample_index",
                "timestamp_ms",
                "session_id",
                "ground_truth",
                "segment",
                "valid",
            ]
            if indices is None:
                indices = {k: z[k] for k in fields}
            assert all(np.array_equal(z[k], indices[k]) for k in fields)
            y, p = z["ground_truth"][z["valid"]], z["prediction"][z["valid"]]
            mat = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
            assert (
                abs(
                    np.mean(2 * mat.diagonal() / np.maximum(1, mat.sum(0) + mat.sum(1)))
                    - m["macro_f1"]
                )
                < 1e-12
            )
        records[b] = dict(
            run=str(run),
            macro_f1=m["macro_f1"],
            parameters=m["head_parameters"],
            peak_MiB=m["peak_MiB"],
            sec_epoch=m["seconds_per_epoch"],
            epoch=m["selected_epoch"],
            seg25=m["temporal"]["segmental"]["f1_at_25"]["f1"],
            boundary200=m["temporal"]["boundary"]["at_200ms"]["f1"],
            per_class=m["per_class"],
            disk_bytes=sum(f.stat().st_size for f in run.rglob("*") if f.is_file()),
        )
    a, b = [
        read(Path(records[k]["run"]) / "metrics.json")["inner"][0] for k in ("H1", "H2")
    ]
    n = min(a["epochs"], b["epochs"])
    assert a["initial"] == b["initial"] and a["orders"][:n] == b["orders"][:n]
    max_sec = max(r["sec_epoch"] for r in records.values())
    save(
        pilot / "gate.json",
        dict(
            status="passed",
            paired=True,
            records=records,
            estimated_training_hours_at_epoch_cap=max_sec
            * 60
            * (180 + 60 * 1.5)
            / 3600,
            estimate_note="Maximum measured pilot mean seconds per epoch times epoch cap, 1.5x for refit, excludes startup and reporting.",
        ),
    )
    assert max(r["peak_MiB"] for r in records.values()) < 8000


def main():
    initialize()
    log("source and P0 verified")
    prepare(pilot, "pilot")
    pilotgate()
    log("development pilot passed")
    prepare(base, "matrix")
    tasks = [
        (b, s, h)
        for s in (42, 43, 44)
        for b in ("H0", "H1", "H2", "L0", "L4")
        for h in "甲乙丙丁"
    ]
    while True:
        todo = [q for q in tasks if not (base / ("%s_%s_%s.json" % q)).exists()]
        log("outer runs complete", len(tasks) - len(todo), "of", len(tasks))
        if not todo:
            break
        cards = available(min(4, len(todo)))
        with ThreadPoolExecutor(len(cards)) as pool:
            futures = [
                pool.submit(
                    execute,
                    g,
                    base,
                    f"fit_{b}_{s}_{h}",
                    ["scripts/train/launch_oxford.py", base, b, s, h],
                    s,
                )
                for g, (b, s, h) in zip(cards, todo)
            ]
            for f in as_completed(futures):
                f.result()
    save(
        base / "trained.json",
        dict(status="completed", outer_runs=60, fits=240, pilot_fits=3),
    )
    for path in [
        "scripts/aggregate/report_oxford_20261221.py",
        "scripts/plot/plot_oxford_20261221.py",
    ]:
        log("report", path, sha(path))
        subprocess.run([PYTHON, path], check=True)
    save(
        base / "finished.json",
        dict(
            status="reported",
            summary_sha=sha("paper/results/20261221_oxford/summary.csv"),
        ),
    )
    log("completed and reported")


if __name__ == "__main__":
    base.mkdir(parents=True, exist_ok=True)
    with (base / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (base / "queue.pid").write_text(str(os.getpid()))
        try:
            if "--verify" in sys.argv:
                print("source files verified", len(initialize()))
            elif not (base / "finished.json").exists():
                main()
        except Exception:
            traceback.print_exc()
            log("stopped safely, inspect logs and resume completed indexes")
            sys.exit(1)
