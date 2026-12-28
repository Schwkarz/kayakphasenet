#!/usr/bin/env python3
"""Launch and audit the 12 frozen B3 outer runs across four idle GPUs."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
PYTHON = Path("/mnt/kayak-lab/conda_envs/kayak/bin/python")
HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_cnn_lstm_four.py"
AUDITOR = HERE / "audit_cnn_lstm_run.py"
TEMPORAL = ROOT / "scripts/eval/temporal_segmentation_metrics_20260913.py"
REGISTRY = ROOT / "experiments/experiment_registry.csv"
LOG_ROOT = ROOT / "runs/_launcher_logs"
PEOPLE = ["甲", "乙", "丙", "丁"]
SEEDS = [42, 43, 44]
SLUG = {"甲": "p01", "乙": "p02", "丙": "p03", "丁": "p04"}
REGISTRY_FIELDS = [
    "run_id", "date", "experiment", "dataset", "model", "seed", "git_commit", "status",
    "best_val_metric", "test_metric", "checkpoint", "notes",
]


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def now_id() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def gpu_status() -> list[dict]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True,
    )
    rows = []
    for line in result.stdout.strip().splitlines():
        index, name, used, free, utilization = [item.strip() for item in line.split(",")]
        rows.append({"index": int(index), "name": name, "used_mib": int(used), "free_mib": int(free), "utilization": int(utilization)})
    return rows


def append_registry(row: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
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


def registry_row(run: Path, status: str, gpu: int | str, note: str = "") -> dict:
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    git_commit = metrics.get("device", {}).get("git_commit", "NO_COMMIT")
    return {
        "run_id": run.name,
        "date": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        "experiment": "B3_CNN_LSTM_four_nested_loso",
        "dataset": "kayak_phase_v2_four_20260912",
        "model": "DenseCNNLSTM",
        "seed": metrics.get("seed", ""),
        "git_commit": git_commit,
        "status": status,
        "best_val_metric": metrics.get("selected_mean_inner_macro_f1", ""),
        "test_metric": metrics.get("macro_f1", ""),
        "checkpoint": str(run / "checkpoints/last.pt") if (run / "checkpoints/last.pt").is_file() else "",
        "notes": f"four-person gold cohort; full labels; nested LOSO; GPU FP32; July excluded; gpu={gpu}; audit={'passed' if status == 'completed' else 'failed'}; {note}".rstrip("; "),
    }


def completed_runs() -> dict[tuple[int, str], Path]:
    found = {}
    for metrics_path in (ROOT / "runs").glob("*/metrics.json"):
        try:
            metrics = json.loads(metrics_path.read_text())
        except Exception:
            continue
        run = metrics_path.parent
        key = (metrics.get("seed"), metrics.get("test_person"))
        if (
            metrics.get("experiment") == "B3_CNN_LSTM"
            and metrics.get("protocol_version") == "cnn-lstm-four-nested-loso-v1-20260916"
            and (run / "artifacts/AUDIT_PASSED").is_file()
            and key[0] in SEEDS and key[1] in PEOPLE
        ):
            found[key] = run
    return found


def postprocess(run: Path) -> tuple[bool, str]:
    temporal = subprocess.run([str(PYTHON), str(TEMPORAL), "--run", str(run)], text=True, capture_output=True)
    (run / "temporal_eval.log").write_text(temporal.stdout + temporal.stderr, encoding="utf-8")
    if temporal.returncode != 0:
        return False, f"temporal evaluator exit={temporal.returncode}"
    audit = subprocess.run([str(PYTHON), str(AUDITOR), "--run", str(run)], text=True, capture_output=True)
    (run / "audit.log").write_text(audit.stdout + audit.stderr, encoding="utf-8")
    if audit.returncode != 0:
        return False, f"audit exit={audit.returncode}"
    return True, ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", required=True, type=Path)
    args = parser.parse_args()
    preflight = args.preflight.resolve()
    if not (preflight / "PASSED").is_file():
        raise SystemExit(f"Passed preflight required: {preflight}")
    gpu_rows = gpu_status()
    if len(gpu_rows) < 4 or any(row["free_mib"] < 12000 or row["utilization"] > 5 for row in gpu_rows[:4]):
        raise SystemExit(f"Four sufficiently idle GPUs required: {gpu_rows}")
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    schedule_id = now_id() + "_b3_cnn_lstm_gpu_schedule"
    schedule_path = LOG_ROOT / f"{schedule_id}.json"
    schedule = {
        "schedule_id": schedule_id,
        "status": "running",
        "protocol": "cnn-lstm-four-nested-loso-v1-20260916",
        "preflight": str(preflight),
        "initial_gpu_status": gpu_rows,
        "tasks": [],
    }
    existing = completed_runs()
    pending = [(seed, person) for seed in SEEDS for person in PEOPLE if (seed, person) not in existing]
    for (seed, person), run in sorted(existing.items()):
        append_registry(registry_row(run, "completed", "previous", f"schedule={schedule_path.name}"))
        schedule["tasks"].append({"seed": seed, "test_person": person, "status": "reused_complete", "run": str(run)})
    dump(schedule_path, schedule)
    active: dict[int, dict] = {}
    failed = False
    next_gpu = 0
    while pending or active:
        while pending and len(active) < 4 and not failed:
            available = [gpu for gpu in range(4) if gpu not in active]
            if not available:
                break
            gpu = available[0]
            seed, person = pending.pop(0)
            run_id = f"{now_id()}_b3_cnn_lstm_test{SLUG[person]}_seed{seed}"
            run = ROOT / "runs" / run_id
            log_path = LOG_ROOT / f"{run_id}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            environment = os.environ.copy()
            environment.update(
                {
                    "CUDA_VISIBLE_DEVICES": str(gpu),
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "PYTHONUNBUFFERED": "1",
                }
            )
            command = [
                str(PYTHON), str(RUNNER), "--test-person", person, "--seed", str(seed),
                "--device", "cuda:0", "--output", str(run),
            ]
            process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT, env=environment)
            active[gpu] = {
                "process": process, "log_handle": log_handle, "log_path": log_path,
                "run": run, "seed": seed, "test_person": person, "started": time.time(),
            }
            task = {"seed": seed, "test_person": person, "gpu": gpu, "status": "running", "run": str(run), "command": command}
            schedule["tasks"].append(task)
            dump(schedule_path, schedule)
            print(json.dumps({"event": "started", **task}, ensure_ascii=False), flush=True)
            next_gpu += 1
        finished = []
        for gpu, item in active.items():
            returncode = item["process"].poll()
            if returncode is not None:
                finished.append((gpu, returncode, item))
        if not finished:
            time.sleep(2)
            continue
        for gpu, returncode, item in finished:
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
                append_registry(registry_row(run, "completed", gpu, f"schedule={schedule_path.name}"))
            else:
                task["status"] = "failed"
                task["failure"] = message
                append_registry(registry_row(run, "failed", gpu, f"{message}; schedule={schedule_path.name}"))
                failed = True
            print(json.dumps({"event": task["status"], "run": str(run), "gpu": gpu, "message": message}, ensure_ascii=False), flush=True)
            del active[gpu]
            dump(schedule_path, schedule)
    schedule["final_gpu_status"] = gpu_status()
    schedule["status"] = "failed" if failed else "completed"
    schedule["completed_count"] = sum(row["status"] in ["completed", "reused_complete"] for row in schedule["tasks"])
    schedule["failed_count"] = sum(row["status"] == "failed" for row in schedule["tasks"])
    schedule["unlaunched"] = [{"seed": seed, "test_person": person} for seed, person in pending]
    dump(schedule_path, schedule)
    print(json.dumps({"status": schedule["status"], "schedule": str(schedule_path), "completed": schedule["completed_count"]}, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
