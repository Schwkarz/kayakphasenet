#!/usr/bin/env python3
"""Launch, evaluate and audit the authorized CPU B1/B2 outer matrices."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
PYTHON = Path("/mnt/kayak-lab/conda_envs/kayak/bin/python")
HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_sklearn_four.py"
AUDITOR = HERE / "audit_sklearn_run.py"
TEMPORAL = ROOT / "scripts/eval/temporal_segmentation_metrics_20260913.py"
REGISTRY = ROOT / "experiments/experiment_registry.csv"
LOG_ROOT = ROOT / "runs/_launcher_logs"
PEOPLE = ["甲", "乙", "丙", "丁"]
SLUG = {"甲": "p01", "乙": "p02", "丙": "p03", "丁": "p04"}
REGISTRY_FIELDS = [
    "run_id", "date", "experiment", "dataset", "model", "seed", "git_commit", "status",
    "best_val_metric", "test_metric", "checkpoint", "notes",
]


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def now_id() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def memory_status() -> dict:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, raw = line.split(":", 1)
        values[key] = int(raw.strip().split()[0])
    return {"available_kib": values["MemAvailable"], "total_kib": values["MemTotal"]}


def load_average() -> tuple[float, float, float]:
    return tuple(os.getloadavg())


def append_registry(row: dict) -> None:
    with REGISTRY.open("a+", newline="", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        existing = list(csv.DictReader(handle))
        if any(item.get("run_id") == row["run_id"] for item in existing):
            return
        handle.seek(0, os.SEEK_END)
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_FIELDS)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def registry_row(run: Path, status: str, worker: int | str, note: str = "") -> dict:
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    model_name = metrics.get("model", "")
    experiment = "B1_RBF_SVM_four_nested_loso" if model_name == "svm" else "B2_RANDOM_FOREST_four_nested_loso"
    return {
        "run_id": run.name,
        "date": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        "experiment": experiment,
        "dataset": "kayak_phase_v2_four_20260912",
        "model": "Handcrafted-RBF-SVM" if model_name == "svm" else "Handcrafted-RandomForest",
        "seed": metrics.get("seed", ""),
        "git_commit": metrics.get("device", {}).get("git_commit", "NO_COMMIT"),
        "status": status,
        "best_val_metric": metrics.get("selected_mean_inner_macro_f1", ""),
        "test_metric": metrics.get("macro_f1", ""),
        "checkpoint": str(run / "checkpoints/last.joblib") if (run / "checkpoints/last.joblib").is_file() else "",
        "notes": f"four-person gold cohort; full labels; nested LOSO; authorized CPU exception; July excluded; worker={worker}; audit={'passed' if status == 'completed' else 'failed'}; {note}".rstrip("; "),
    }


def completed_runs() -> dict[tuple[str, int, str], Path]:
    found = {}
    for path in (ROOT / "runs").glob("*/metrics.json"):
        try:
            metrics = json.loads(path.read_text())
        except Exception:
            continue
        run = path.parent
        if (
            metrics.get("status") == "complete"
            and metrics.get("protocol_version") == "sklearn-handcrafted-four-nested-loso-v1-20260916"
            and metrics.get("model") in ["svm", "rf"]
            and (run / "artifacts/AUDIT_PASSED").is_file()
        ):
            key = (metrics["model"], int(metrics["seed"]), metrics["test_person"])
            if key in found:
                raise RuntimeError(f"Duplicate audited completed run for {key}")
            found[key] = run
    return found


def postprocess(run: Path) -> tuple[bool, str]:
    temporal = subprocess.run([str(PYTHON), str(TEMPORAL), "--run", str(run)], text=True, capture_output=True)
    (run / "temporal_eval.log").write_text(temporal.stdout + temporal.stderr)
    if temporal.returncode != 0:
        return False, f"temporal evaluator exit={temporal.returncode}"
    audit = subprocess.run([str(PYTHON), str(AUDITOR), "--run", str(run)], text=True, capture_output=True)
    (run / "audit.log").write_text(audit.stdout + audit.stderr)
    if audit.returncode != 0:
        return False, f"audit exit={audit.returncode}"
    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--models", choices=["both", "svm", "rf"], default="both")
    parser.add_argument("--max-processes", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.max_processes <= 4:
        raise SystemExit("--max-processes must be between 1 and 4")
    preflight = args.preflight.resolve()
    if not (preflight / "PASSED").is_file():
        raise SystemExit(f"Passed B1/B2 preflight required: {preflight}")
    memory = memory_status()
    load = load_average()
    if memory["available_kib"] < 32 * 1024 * 1024 or load[0] > 20:
        raise SystemExit(f"Insufficient idle CPU resources: memory={memory}, load={load}")
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    schedule_id = now_id() + "_b1_b2_cpu_schedule"
    schedule_path = LOG_ROOT / f"{schedule_id}.json"
    schedule = {
        "schedule_id": schedule_id,
        "status": "running",
        "protocol": "sklearn-handcrafted-four-nested-loso-v1-20260916",
        "preflight": str(preflight),
        "authorized_cpu_exception": True,
        "initial_memory": memory,
        "initial_load_average": load,
        "requested_models": args.models,
        "max_outer_processes": args.max_processes,
        "rf_threads_per_fit": 4,
        "tasks": [],
    }
    tasks = []
    if args.models in ["both", "svm"]:
        tasks.extend(("svm", 42, person) for person in PEOPLE)
    if args.models in ["both", "rf"]:
        tasks.extend(("rf", seed, person) for seed in [42, 43, 44] for person in PEOPLE)
    task_set = set(tasks)
    existing = {key: run for key, run in completed_runs().items() if key in task_set}
    pending = [task for task in tasks if task not in existing]
    for key, run in sorted(existing.items()):
        append_registry(registry_row(run, "completed", "previous", f"schedule={schedule_path.name}"))
        schedule["tasks"].append({"model": key[0], "seed": key[1], "test_person": key[2], "status": "reused_complete", "run": str(run)})
    dump(schedule_path, schedule)
    active: dict[int, dict] = {}
    failed = False
    while pending or active:
        while pending and len(active) < args.max_processes and not failed:
            workers = [worker for worker in range(args.max_processes) if worker not in active]
            if not workers:
                break
            worker = workers[0]
            model_name, seed, person = pending.pop(0)
            run_id = f"{now_id()}_b{'1_svm' if model_name == 'svm' else '2_rf'}_test{SLUG[person]}_seed{seed}"
            run = ROOT / "runs" / run_id
            log_path = LOG_ROOT / f"{run_id}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            environment = os.environ.copy()
            environment.update(
                {
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1",
                }
            )
            command = [
                str(PYTHON), str(RUNNER), "--model", model_name, "--test-person", person,
                "--seed", str(seed), "--output", str(run),
            ]
            process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT, env=environment)
            active[worker] = {
                "process": process, "log_handle": log_handle, "log_path": log_path, "run": run,
                "model": model_name, "seed": seed, "test_person": person, "started": time.time(),
            }
            task = {"model": model_name, "seed": seed, "test_person": person, "worker": worker, "status": "running", "run": str(run), "command": command}
            schedule["tasks"].append(task)
            dump(schedule_path, schedule)
            print(json.dumps({"event": "started", **task}, ensure_ascii=False), flush=True)
        finished = []
        for worker, item in active.items():
            returncode = item["process"].poll()
            if returncode is not None:
                finished.append((worker, returncode, item))
        if not finished:
            time.sleep(2)
            continue
        for worker, returncode, item in finished:
            item["log_handle"].close()
            run = item["run"]
            if run.is_dir():
                shutil.copy2(item["log_path"], run / "train.log")
            task = next(row for row in schedule["tasks"] if row.get("run") == str(run))
            task["elapsed_seconds"] = time.time() - item["started"]
            if returncode == 0 and run.is_dir():
                passed, message = postprocess(run)
            else:
                passed, message = False, f"trainer exit={returncode}"
            if passed:
                task["status"] = "completed"
                append_registry(registry_row(run, "completed", worker, f"schedule={schedule_path.name}"))
            else:
                task["status"] = "failed"
                task["failure"] = message
                append_registry(registry_row(run, "failed", worker, f"{message}; schedule={schedule_path.name}"))
                failed = True
            print(json.dumps({"event": task["status"], "run": str(run), "worker": worker, "message": message}, ensure_ascii=False), flush=True)
            del active[worker]
            dump(schedule_path, schedule)
    schedule["final_memory"] = memory_status()
    schedule["final_load_average"] = load_average()
    schedule["status"] = "failed" if failed else "completed"
    schedule["completed_count"] = sum(item["status"] in ["completed", "reused_complete"] for item in schedule["tasks"])
    schedule["failed_count"] = sum(item["status"] == "failed" for item in schedule["tasks"])
    schedule["unlaunched"] = [{"model": model, "seed": seed, "test_person": person} for model, seed, person in pending]
    dump(schedule_path, schedule)
    print(json.dumps({"status": schedule["status"], "schedule": str(schedule_path), "completed": schedule["completed_count"], "failed": schedule["failed_count"]}, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
