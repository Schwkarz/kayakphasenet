#!/usr/bin/env python3
"""Build the immutable four-person handcrafted-feature cache for B1/B2."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/kayak-lab/SLIP/kayak")
HERE = Path(__file__).resolve().parent
COMMON_DIR = ROOT / "src/main/common_four_deterministic"
sys.path[:0] = [str(COMMON_DIR), str(HERE)]
import common_four as common  # noqa: E402
from handcrafted_features import extract_features, feature_names, self_test  # noqa: E402

PROTOCOL = ROOT / "configs/external_baselines_20260916/sklearn_protocol.yaml"
CACHE = ROOT / "data/derived/handcrafted_features_four_20260916_v2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_existing() -> dict:
    manifest_path = CACHE / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Cache directory exists without a complete manifest: {CACHE}")
    record = json.loads(manifest_path.read_text())
    if record["protocol_sha256"] != sha256(PROTOCOL) or record["source_manifest_sha256"] != common.sha(common.MANIFEST):
        raise RuntimeError("Existing cache belongs to a different frozen protocol or manifest")
    for item in record["files"].values():
        path = Path(item["path"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"Existing cache file invalid: {path}")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-record", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_record.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        if CACHE.exists():
            record = validate_existing()
            dump(output, {"status": "reused_valid", "cache": str(CACHE), "manifest_sha256": sha256(CACHE / "manifest.json")})
            print(json.dumps({"status": "reused_valid", "cache": str(CACHE)}, ensure_ascii=False))
            return 0
        CACHE.mkdir(parents=True, exist_ok=False)
        protocol_text = PROTOCOL.read_text(encoding="utf-8")
        if "status: frozen_before_results" not in protocol_text or "dimension: 152" not in protocol_text or "july_used: false" not in protocol_text:
            raise AssertionError("Frozen handcrafted protocol invalid")
        test_record = self_test()
        manifest = common.manifest()
        record = {
            "version": "handcrafted-features-four-v2-20260916",
            "cache": str(CACHE),
            "source_manifest": str(common.MANIFEST),
            "source_manifest_sha256": common.sha(common.MANIFEST),
            "protocol": str(PROTOCOL),
            "protocol_sha256": sha256(PROTOCOL),
            "extractor": str(HERE / "handcrafted_features.py"),
            "extractor_sha256": sha256(HERE / "handcrafted_features.py"),
            "included": common.INCLUDED,
            "excluded": common.EXCLUDED,
            "july_used": False,
            "dimension": 152,
            "feature_names": feature_names(),
            "self_test": test_record,
            "files": {},
        }
        first_repeat_checked = False
        for row in manifest["sessions"]:
            for role in ["train", "eval"]:
                raw = common.data_for(row, role, features=False)
                features = extract_features(raw["x"])
                if not first_repeat_checked:
                    repeat = extract_features(raw["x"][:2], chunk_windows=1)
                    if not np.array_equal(features[:2], repeat):
                        raise AssertionError("Feature extraction repeatability failed")
                    record["repeatability"] = {"exact_equal": True, "probe_windows": 2, "max_abs_difference": 0.0}
                    first_repeat_checked = True
                path = CACHE / f"{row['slug']}_{role}.npz"
                np.savez_compressed(path, x=features, y=raw["y"], t=raw["t"], start=raw["start"])
                key = f"{row['slug']}_{role}"
                record["files"][key] = {
                    "path": str(path),
                    "sha256": sha256(path),
                    "athlete_id": row["athlete_id"],
                    "role": role,
                    "shape": list(features.shape),
                    "valid_points": int((raw["y"] >= 0).sum()),
                    "source_npz_sha256": row["aligned_npz_sha256"],
                }
                print(json.dumps({"event": "cached", "athlete": row["athlete_id"], "role": role, "shape": list(features.shape)}, ensure_ascii=False), flush=True)
        record["elapsed_seconds"] = time.time() - started
        record["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        dump(CACHE / "manifest.json", record)
        dump(output, {"status": "created", "cache": str(CACHE), "manifest_sha256": sha256(CACHE / "manifest.json"), "elapsed_seconds": record["elapsed_seconds"]})
        print(json.dumps({"status": "created", "cache": str(CACHE), "elapsed_seconds": record["elapsed_seconds"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        failure = {"status": "failed", "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        dump(output, failure)
        if CACHE.exists() and not (CACHE / "manifest.json").exists():
            dump(CACHE / "failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
