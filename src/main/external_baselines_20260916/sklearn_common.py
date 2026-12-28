"""Shared frozen data and artifact utilities for the CPU SVM/RF baselines."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
HERE = Path(__file__).resolve().parent
COMMON_DIR = ROOT / "src/main/common_four_deterministic"
sys.path.insert(0, str(COMMON_DIR))
import common_four as common  # noqa: E402

PROTOCOL = ROOT / "configs/external_baselines_20260916/sklearn_protocol.yaml"
CACHE = ROOT / "data/derived/handcrafted_features_four_20260916_v2"
TEMPORAL = ROOT / "scripts/eval/temporal_segmentation_metrics_20260913.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=json_default) + "\n", encoding="utf-8")


def command_text(command: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    return (result.stdout + result.stderr).strip()


def validate_cache() -> dict:
    record = json.loads((CACHE / "manifest.json").read_text())
    if record["protocol_sha256"] != sha256(PROTOCOL) or record["source_manifest_sha256"] != common.sha(common.MANIFEST):
        raise AssertionError("Handcrafted cache protocol/manifest mismatch")
    if record["dimension"] != 152 or record["included"] != common.INCLUDED or record["excluded"] != common.EXCLUDED or record["july_used"]:
        raise AssertionError("Handcrafted cache cohort or feature contract invalid")
    for item in record["files"].values():
        path = Path(item["path"])
        if sha256(path) != item["sha256"]:
            raise AssertionError(f"Handcrafted cache hash mismatch: {path}")
    return record


def load_features(row: dict, role: str, cache_manifest: dict) -> dict:
    key = f"{row['slug']}_{role}"
    item = cache_manifest["files"][key]
    with np.load(item["path"]) as saved:
        result = {name: saved[name] for name in saved.files}
    if result["x"].shape[1:] != (400, 152) or result["y"].shape != result["x"].shape[:2]:
        raise AssertionError(f"Invalid cached feature shape: {key}")
    return result


def flatten_people(names: list[str], data: dict[str, dict]) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []
    for name in names:
        valid = data[name]["y"] >= 0
        features.append(data[name]["x"][valid])
        labels.append(data[name]["y"][valid])
    return np.concatenate(features).astype(np.float32, copy=False), np.concatenate(labels).astype(np.int64, copy=False)


def class_counts_and_weights(labels: np.ndarray) -> tuple[np.ndarray, dict[int, float]]:
    counts = np.bincount(labels, minlength=4).astype(np.int64)
    if np.any(counts == 0):
        raise AssertionError(f"Empty training class: {counts.tolist()}")
    values = counts.sum() / (4.0 * counts.astype(np.float64))
    return counts, {index: float(value) for index, value in enumerate(values)}


def capture_environment(out: Path) -> dict:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "device": "cpu",
        "cpu_count_visible": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpu": command_text(["bash", "-lc", "lscpu | sed -n '1,24p'"]),
        "memory_start": command_text(["free", "-h"]),
    }
    dump_json(out / "environment.json", info)
    (out / "environment.txt").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    (out / "pip_freeze.txt").write_text(command_text([sys.executable, "-m", "pip", "freeze"]) + "\n")
    git_status = command_text(["git", "status", "--short", "--branch"], ROOT)
    git_commit = command_text(["git", "rev-parse", "HEAD"], ROOT)
    if "fatal:" in git_commit:
        git_commit = "NO_COMMIT"
    (out / "git_status.txt").write_text(git_status + "\n")
    (out / "git_commit.txt").write_text(git_commit + "\n")
    info["git_commit"] = git_commit
    return info


def copy_sources(out: Path, extra: list[Path]) -> dict:
    snapshot = out / "artifacts/code_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    sources = [PROTOCOL, HERE / "handcrafted_features.py", HERE / "sklearn_common.py", COMMON_DIR / "common_four.py", TEMPORAL] + extra
    records = {}
    for source in sources:
        destination = snapshot / source.name
        shutil.copy2(source, destination)
        records[str(source)] = {"sha256": sha256(source), "snapshot": str(destination)}
    dump_json(out / "artifacts/source_hashes.json", records)
    return records


def save_checkpoint(path: Path, payload: dict) -> None:
    joblib.dump(payload, path, compress=3)


def load_checkpoint(path: Path) -> dict:
    return joblib.load(path)
