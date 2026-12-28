#!/usr/bin/env python3
"""Precompute immutable per-session Frozen-SLIP features for formal E1 folds."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--e1-script", type=Path, required=True)
    p.add_argument("--slip-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample-rate", type=int, default=100)
    p.add_argument("--window-seconds", type=float, default=4.0)
    p.add_argument("--train-stride-seconds", type=float, default=2.0)
    p.add_argument("--eval-stride-seconds", type=float, default=4.0)
    p.add_argument("--min-valid-fraction", type=float, default=0.95)
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--encoder-batch-size", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("e1_base_cache", path.resolve())
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    started = time.time()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty cache: {output}")
    output.mkdir(parents=True, exist_ok=True)
    e1 = load_module(args.e1_script)
    version, sessions = e1.load_manifest(args.manifest, allow_unready=False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    encoder, prepare_patches, encoder_info = e1.load_slip_encoder(
        args.slip_root, args.checkpoint, device
    )
    width = round(args.window_seconds * args.sample_rate)
    strides = {
        "train": round(args.train_stride_seconds * args.sample_rate),
        "eval": round(args.eval_stride_seconds * args.sample_rate),
    }
    manifest_hash = sha256(args.manifest)
    entries: list[dict[str, Any]] = []
    for session in sessions:
        for mode, stride in strides.items():
            records = e1.build_windows([session], width, stride, args.min_valid_fraction)
            if not records:
                raise ValueError(f"{session.session_id}/{mode}: no valid windows")
            features, patch_labels, sample_labels = e1.extract_tokens(
                encoder, prepare_patches, records, args.patch_size,
                args.encoder_batch_size, device,
            )
            filename = f"{session.session_id}_{mode}.npz"
            path = output / filename
            np.savez_compressed(
                path,
                features=features.astype(np.float32),
                patch_labels=patch_labels.astype(np.int64),
                sample_labels=sample_labels.astype(np.int64),
                window_starts=np.asarray([x.start_sample for x in records], dtype=np.int64),
                athlete_id=np.asarray(session.athlete_id),
                session_id=np.asarray(session.session_id),
            )
            entries.append({
                "athlete_id": session.athlete_id,
                "session_id": session.session_id,
                "mode": mode,
                "stride_samples": stride,
                "window_count": len(records),
                "feature_shape": list(features.shape),
                "path": str(path),
                "sha256": sha256(path),
                "source_aligned_npz": session.aligned_npz,
                "source_aligned_npz_sha256": session.aligned_npz_sha256,
            })
            print(json.dumps(entries[-1], ensure_ascii=False), flush=True)
            del features, patch_labels, sample_labels
    cache_manifest = {
        "cache_version": "e1_frozen_slip_features_v1",
        "created_at_unix": time.time(),
        "dataset_version": version,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": manifest_hash,
        "slip_root": str(args.slip_root.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": encoder_info["checkpoint_sha256"],
        "encoder_config": encoder_info["config"],
        "encoder_total_parameters": encoder_info["total_parameters"],
        "encoder_trainable_parameters": encoder_info["trainable_parameters"],
        "sample_rate": args.sample_rate,
        "window_seconds": args.window_seconds,
        "window_samples": width,
        "train_stride_seconds": args.train_stride_seconds,
        "eval_stride_seconds": args.eval_stride_seconds,
        "min_valid_fraction": args.min_valid_fraction,
        "patch_size": args.patch_size,
        "encoder_batch_size": args.encoder_batch_size,
        "elapsed_seconds": time.time() - started,
        "entries": entries,
    }
    write_json(output / "cache_manifest.json", cache_manifest)
    print(json.dumps({"status": "completed", "cache_manifest": str(output / "cache_manifest.json"),
                      "entry_count": len(entries)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
