#!/usr/bin/env python3
"""Launch and register all seven formal outer folds for E0 or E1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import torch
import yaml


ATHLETE_SLUGS = {"甲": "p01", "庚": "p07", "乙": "p02", "戊": "p05", "丙": "p03", "己": "p06", "丁": "p04"}
REGISTRY_FIELDS = [
    "run_id", "date", "experiment", "dataset", "model", "seed", "git_commit",
    "status", "best_val_metric", "test_metric", "checkpoint", "notes",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--experiment", choices=["e0", "e1"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-parallel", type=int, default=4)
    p.add_argument("--cache-manifest", type=Path)
    return p.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_text(command: list[str], cwd: Path) -> tuple[int, str]:
    result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    return result.returncode, result.stdout


def provenance(project: Path, source_files: list[Path]) -> tuple[str, str, str]:
    outer = project.parent
    rc, commit = run_text(["git", "rev-parse", "HEAD"], outer)
    commit = commit.strip() if rc == 0 else "NO_COMMIT"
    _, branch = run_text(["git", "branch", "--show-current"], outer)
    _, status = run_text(["git", "status", "--short"], outer)
    slip = outer / "SLIP"
    _, slip_commit = run_text(["git", "rev-parse", "HEAD"], slip)
    _, slip_branch = run_text(["git", "branch", "--show-current"], slip)
    _, slip_status = run_text(["git", "status", "--short"], slip)
    hashes = "\n".join(f"{sha256(path)}  {path}" for path in source_files)
    git_text = (
        f"kayak_outer_branch={branch.strip()}\n"
        f"kayak_outer_commit={commit}\n"
        f"kayak_outer_dirty={bool(status.strip())}\n"
        f"kayak_outer_status:\n{status}\n"
        f"slip_branch={slip_branch.strip()}\n"
        f"slip_commit={slip_commit.strip()}\n"
        f"slip_dirty={bool(slip_status.strip())}\n"
        f"slip_status:\n{slip_status}\n"
        f"source_sha256:\n{hashes}\n"
    )
    env_text = (
        f"python={os.sys.version.replace(chr(10), ' ')}\n"
        f"python_executable={os.sys.executable}\n"
        f"torch={torch.__version__}\n"
        f"torch_cuda={torch.version.cuda}\n"
        f"cudnn={torch.backends.cudnn.version()}\n"
        f"gpu_count={torch.cuda.device_count()}\n"
    )
    for package in ("numpy", "sklearn", "sympy", "hydra", "yaml", "matplotlib"):
        module = __import__(package)
        env_text += f"{package}={getattr(module, '__version__', 'unknown')}\n"
    _, smi = run_text([
        "nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader",
    ], project)
    env_text += "nvidia_smi:\n" + smi
    return commit, git_text, env_text


def append_registry(project: Path, row: dict[str, Any]) -> None:
    path = project / "experiments/experiment_registry.csv"
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(encoding="utf-8") as f:
            header = next(csv.reader(f))
        if header != REGISTRY_FIELDS:
            raise RuntimeError(f"registry header mismatch: {header}")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_failure(run_dir: Path, run_id: str, error: str) -> None:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        metrics_path.write_text(json.dumps({"status": "failed", "run_id": run_id,
                                            "error": error}, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
    summary = run_dir / "summary.md"
    if not summary.exists():
        summary.write_text(
            f"# {run_id}\n\n- 状态：failed\n- 失败信息：`{error}`\n- 训练日志：`{run_dir / 'train.log'}`\n- 已完成 step：见 train.log。\n- checkpoint：检查 checkpoints/；失败 run 不删除。\n",
            encoding="utf-8",
        )


def main() -> int:
    args = parse_args()
    project = args.project_root.resolve()
    python = Path(os.sys.executable).resolve()
    expected_python = Path("/mnt/kayak-lab/conda_envs/kayak/bin/python").resolve()
    if python != expected_python:
        raise RuntimeError(f"launcher must use {expected_python}, got {python}")
    manifest = project / "data/manifests/kayak_phase_v1/frozen_manifest.json"
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    athletes = [x["athlete_id"] for x in manifest_payload["sessions"]]
    if set(athletes) != set(ATHLETE_SLUGS) or len(athletes) != 7:
        raise ValueError(f"unexpected athlete set: {athletes}")
    if args.experiment == "e1" and (args.cache_manifest is None or not args.cache_manifest.is_file()):
        raise ValueError("E1 requires an existing --cache-manifest")

    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M")
    if args.experiment == "e0":
        runner = project / "src/main/e0_tcn_cnn/run_formal_outer_fold.py"
        base_script = project / "src/main/e0_tcn_cnn/train_e0.py"
        config_path = project / "configs/e0_tcn_cnn.yaml"
        experiment_name = "E0"
        model_name = "RawImuTCN"
        source_files = [runner, base_script, project / "scripts/train/launch_formal_folds.py", config_path]
    else:
        runner = project / "src/main/e1_frozen_slip_linear/run_formal_outer_fold.py"
        base_script = project / "src/main/e1_frozen_slip_linear/train_e1.py"
        config_path = project / "configs/e1_frozen_slip_linear.yaml"
        experiment_name = "E1"
        model_name = "FrozenSLIP+Linear"
        source_files = [runner, base_script, project / "scripts/train/launch_formal_folds.py", config_path,
                        args.cache_manifest]
    commit, git_text, env_text = provenance(project, source_files)
    base_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    tasks: list[dict[str, Any]] = []
    for athlete in athletes:
        run_id = f"{timestamp}_{args.experiment}_test{ATHLETE_SLUGS[athlete]}_seed{args.seed}"
        run_dir = project / "runs" / run_id
        if run_dir.exists():
            raise FileExistsError(f"run already exists: {run_dir}")
        tasks.append({"athlete": athlete, "run_id": run_id, "run_dir": run_dir})

    active: list[dict[str, Any]] = []
    available_gpus = list(range(args.max_parallel))
    failures = 0
    while tasks or active:
        while tasks and available_gpus:
            task = tasks.pop(0)
            gpu = available_gpus.pop(0)
            run_dir: Path = task["run_dir"]
            for directory in ("checkpoints", "figures/data", "predictions", "artifacts"):
                (run_dir / directory).mkdir(parents=True, exist_ok=False)
            command = [
                str(python), str(runner), "--manifest", str(manifest),
                "--test-athlete", task["athlete"], "--output-dir", str(run_dir),
                "--run-id", task["run_id"], "--seed", str(args.seed), "--device", f"cuda:{gpu}",
            ]
            resolved = {
                "run_id": task["run_id"], "date": timestamp[:8], "experiment": experiment_name,
                "paper_category": "baseline comparison", "seed": args.seed,
                "test_athlete": task["athlete"], "outer_train_athletes": [x for x in athletes if x != task["athlete"]],
                "inner_validation_protocol": "each of six outer-train athletes held out once",
                "test_protocol": "evaluate once after nested selection and six-athlete refit",
                "dataset_version": manifest_payload["dataset_version"],
                "manifest": str(manifest), "manifest_sha256": sha256(manifest),
                "base_config": base_config, "device": f"cuda:{gpu}",
                "agent_instructions": "/mnt/kayak-lab/agent.md",
                "agent_sha256": sha256(Path("/mnt/kayak-lab/agent.md")),
            }
            if args.experiment == "e0":
                train = base_config["training"]
                data = base_config["data"]
                command += [
                    "--e0-script", str(base_script), "--sample-rate", str(data["sample_rate"]),
                    "--window-seconds", str(data["window_seconds"]),
                    "--train-stride-seconds", str(data["train_stride_seconds"]),
                    "--eval-stride-seconds", str(data["eval_stride_seconds"]),
                    "--min-valid-fraction", str(data["min_valid_fraction"]),
                    "--batch-size", str(train["batch_size"]), "--epochs", str(train["epochs"]),
                    "--patience", str(train["patience"]), "--learning-rate", str(train["learning_rate"]),
                    "--weight-decay", str(train["weight_decay"]), "--num-workers", "0",
                ]
            else:
                train = base_config["training"]
                command += [
                    "--e1-script", str(base_script), "--cache-manifest", str(args.cache_manifest.resolve()),
                    "--c-grid", *[str(x) for x in train["c_grid"]],
                    "--max-iter", str(train["max_iter"]),
                ]
                resolved["cache_manifest"] = str(args.cache_manifest.resolve())
                resolved["cache_manifest_sha256"] = sha256(args.cache_manifest.resolve())
            (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False),
                                                  encoding="utf-8")
            (run_dir / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
            (run_dir / "git_commit.txt").write_text(git_text, encoding="utf-8")
            (run_dir / "environment.txt").write_text(env_text, encoding="utf-8")
            log = (run_dir / "train.log").open("w", encoding="utf-8")
            process = subprocess.Popen(command, cwd=project, stdout=log, stderr=subprocess.STDOUT, text=True)
            task.update({"gpu": gpu, "process": process, "log": log, "started": time.time(),
                         "commit": commit, "experiment_name": experiment_name, "model_name": model_name})
            active.append(task)
            print(f"START {task['run_id']} athlete={task['athlete']} gpu={gpu} pid={process.pid}", flush=True)

        time.sleep(2)
        for task in list(active):
            code = task["process"].poll()
            if code is None:
                continue
            task["log"].close()
            active.remove(task)
            available_gpus.append(task["gpu"])
            available_gpus.sort()
            run_dir = task["run_dir"]
            status = "completed" if code == 0 else "failed"
            error = "" if code == 0 else f"process_exit_code={code}"
            if code != 0:
                failures += 1
                write_failure(run_dir, task["run_id"], error)
            metrics_path = run_dir / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
            checkpoint = metrics.get("official_checkpoint", "")
            append_registry(project, {
                "run_id": task["run_id"],
                "date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                "experiment": task["experiment_name"],
                "dataset": manifest_payload["dataset_version"],
                "model": task["model_name"],
                "seed": args.seed,
                "git_commit": task["commit"],
                "status": status,
                "best_val_metric": metrics.get("best_val_metric", ""),
                "test_metric": metrics.get("test_metric", ""),
                "checkpoint": checkpoint,
                "notes": f"outer_test={task['athlete']}; gpu={task['gpu']}; {error}",
            })
            with (project / "experiments/README.md").open("a", encoding="utf-8") as f:
                f.write(
                    f"\n## {task['run_id']}\n\n- 目的：{experiment_name} baseline 外层折。\n"
                    f"- 变化：测试运动员 `{task['athlete']}`，seed={args.seed}。\n"
                    f"- 状态：{status}。\n- 结果：`{metrics_path}`。\n"
                    f"- 论文使用：完成全部 7 折聚合后判断。\n"
                )
            print(f"FINISH {task['run_id']} status={status} seconds={time.time()-task['started']:.1f}", flush=True)
    print(json.dumps({"experiment": args.experiment, "failures": failures}, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
