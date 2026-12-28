#!/usr/bin/env python3
"""Preflight the frozen B3 CNN-LSTM protocol before any formal outer test is run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
COMMON_DIR = ROOT / "src/main/common_four_deterministic"
MODEL_DIR = ROOT / "src/main/external_baselines_20260916"
sys.path[:0] = [str(COMMON_DIR), str(MODEL_DIR)]

import common_four as common  # noqa: E402
from cnn_lstm_model import DenseCNNLSTM, parameter_count  # noqa: E402

PROTOCOL = ROOT / "configs/external_baselines_20260916/cnn_lstm_protocol.yaml"
PRIMARY_RESULTS = ROOT / "paper/results/20260914_four_gold_primary_v3_microf1/per_run_results.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def command_text(command: list[str]) -> str:
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    return (result.stdout + result.stderr).strip()


def deterministic_setup(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    failure = None
    record = {"status": "failed", "checks": {}}
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.set_device(0)
        deterministic_setup(20260916)
        protocol_text = PROTOCOL.read_text(encoding="utf-8")
        required_fragments = [
            "status: frozen_before_results",
            "cohort: [甲, 乙, 丙, 丁]",
            "excluded: [戊, 己]",
            "july_used: false",
            "hidden_size: [64, 128]",
            "learning_rate: [0.0003, 0.001, 0.003]",
            "precision: GPU FP32; AMP disabled; TF32 disabled",
        ]
        missing = [fragment for fragment in required_fragments if fragment not in protocol_text]
        if missing:
            raise AssertionError(f"Frozen protocol fragments missing: {missing}")
        record["checks"]["protocol"] = {"sha256": sha256(PROTOCOL), "required_fragments": "passed"}

        manifest = common.manifest()
        rows = {row["athlete_id"]: row for row in manifest["sessions"]}
        if list(rows) != common.INCLUDED or common.EXCLUDED != ["戊", "己"]:
            raise AssertionError("Four-person cohort is not the frozen gold cohort")
        if any("july" in str(row).lower() or "2026-07" in str(row) for row in manifest["sessions"]):
            raise AssertionError("July data unexpectedly present in gold manifest")
        gap = common.gap_test()

        with PRIMARY_RESULTS.open(encoding="utf-8-sig") as handle:
            primary_rows = list(csv.DictReader(handle))
        contract = {}
        for person in common.INCLUDED:
            current = common.data_for(rows[person], "eval", features=False)
            match = [
                row for row in primary_rows
                if row["experiment"] == "E0" and row["seed"] == "42" and row["test_athlete"] == person
            ]
            if len(match) != 1:
                raise AssertionError(f"Expected one E0 seed42 reference for {person}, got {len(match)}")
            reference_path = ROOT / "runs" / match[0]["run_id"] / "predictions/test_predictions.npz"
            with np.load(reference_path) as reference:
                labels_equal = np.array_equal(current["y"], reference["labels"])
                starts_equal = np.array_equal(current["start"], reference["start"])
                timestamps_equal = np.array_equal(current["t"], reference["timestamp_ms"])
            if not labels_equal or not starts_equal or not timestamps_equal:
                raise AssertionError(f"Evaluation contract differs from published E0 for {person}")
            support = int((current["y"] >= 0).sum())
            with np.load(reference_path) as reference:
                reference_support = int((reference["labels"] >= 0).sum())
            if support != reference_support:
                raise AssertionError(f"Published evaluation-support mismatch for {person}: {support} != {reference_support}")
            contract[person] = {
                "reference_run": match[0]["run_id"],
                "reference_predictions_sha256": sha256(reference_path),
                "shape": list(current["x"].shape),
                "support": support,
                "manifest_valid_samples_before_windowing": int(rows[person]["valid_samples"]),
                "excluded_unwindowed_tail_samples": int(rows[person]["valid_samples"]) - support,
                "labels_exact": labels_equal,
                "timestamps_exact": timestamps_equal,
                "starts_exact": starts_equal,
                "class_counts": np.bincount(current["y"][current["y"] >= 0], minlength=4).tolist(),
            }
        record["checks"]["data_contract"] = {"manifest_sha256": common.sha(common.MANIFEST), "gap": gap, "people": contract}

        gpu_checks = {}
        for hidden_size in (64, 128):
            deterministic_setup(1000 + hidden_size)
            model_a = DenseCNNLSTM(hidden_size).cuda()
            x = torch.linspace(-2, 2, steps=2 * 6 * 400, device="cuda", dtype=torch.float32).reshape(2, 6, 400)
            y = torch.arange(800, device="cuda").reshape(2, 400) % 4
            logits_a = model_a(x)
            if logits_a.shape != (2, 4, 400) or not torch.isfinite(logits_a).all():
                raise AssertionError(f"Invalid forward result for hidden={hidden_size}")
            loss = F.cross_entropy(logits_a.transpose(1, 2).reshape(-1, 4), y.reshape(-1))
            loss.backward()
            if not all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model_a.parameters()):
                raise AssertionError(f"Invalid gradients for hidden={hidden_size}")
            state_a = {key: value.detach().cpu().clone() for key, value in model_a.state_dict().items()}
            output_a = logits_a.detach().cpu()
            del model_a, logits_a, loss
            torch.cuda.empty_cache()
            deterministic_setup(1000 + hidden_size)
            model_b = DenseCNNLSTM(hidden_size).cuda()
            logits_b = model_b(x).detach().cpu()
            initialized_exact = all(torch.equal(state_a[key], value.cpu()) for key, value in model_b.state_dict().items())
            forward_exact = torch.equal(output_a, logits_b)
            if not initialized_exact or not forward_exact:
                raise AssertionError(f"Deterministic repeat failed for hidden={hidden_size}")
            gpu_checks[str(hidden_size)] = {
                "parameter_count": parameter_count(hidden_size),
                "output_shape": list(logits_b.shape),
                "loss_finite": True,
                "gradients_finite": True,
                "initialization_exact": initialized_exact,
                "forward_exact": forward_exact,
            }
            del model_b, logits_b
            torch.cuda.empty_cache()
        record["checks"]["gpu"] = {
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "precision": "float32",
            "amp": False,
            "tf32": False,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "architectures": gpu_checks,
        }
        record["source_hashes"] = {
            str(PROTOCOL): sha256(PROTOCOL),
            str(MODEL_DIR / "cnn_lstm_model.py"): sha256(MODEL_DIR / "cnn_lstm_model.py"),
            str(MODEL_DIR / "run_cnn_lstm_four.py"): sha256(MODEL_DIR / "run_cnn_lstm_four.py"),
            str(COMMON_DIR / "common_four.py"): sha256(COMMON_DIR / "common_four.py"),
            str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
        }
        record["nvidia_smi"] = command_text(["nvidia-smi"])
        record["status"] = "passed"
        dump(out / "preflight.json", record)
        (out / "PASSED").write_text("cnn-lstm preflight passed\n")
        print(json.dumps({"status": "passed", "output": str(out)}, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        import traceback

        failure = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        record["failure"] = failure
        dump(out / "preflight.json", record)
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
