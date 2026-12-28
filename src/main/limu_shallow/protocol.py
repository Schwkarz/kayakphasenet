import sys, os, json, subprocess, shutil, hashlib, random
from pathlib import Path
import numpy as np
import torch, yaml
from encoders import UP

HERE = Path("src/main/limu_shallow")
CONFIG = Path("configs/limu_shallow")
cfg = yaml.safe_load((CONFIG / "protocol.yaml").read_text())
MF = Path("data/manifests") / cfg["dataset"] / "frozen_manifest.json"
CACHE = Path("data/derived/slip_features_v2_four_deterministic_20260912_b0845831")
OLD = Path("src/main/common_four_deterministic")
sys.path.extend([str(OLD.resolve()), str(Path("scripts/eval").resolve())])
import common_four as old
from common_four import sha, dump
import temporal_segmentation_metrics_20260913 as temporal
import recompute_segmental_f1_official_20260914 as official


def read(p):
    return json.loads(Path(p).read_text())


def sources():
    files = (
        list(HERE.glob("*.py"))
        + [Path("scripts/train/pilot_limu_shallow.sh")]
        + list(Path("src/main/other_pretrained_imu").glob("*.py"))
        + list(Path("scripts").glob("*/*limu_shallow.py"))
        + [
            Path("scripts/eval/diagnose_other_pretrained_imu_features.py"),
            Path("scripts/aggregate/report_other_pretrained_imu_pilot.py"),
        ]
        + list(CONFIG.glob("*"))
        + list(Path("scripts").glob("*/*other_pretrained_imu.py"))
        + list(UP.rglob("*"))
    )
    files += [
        Path(x.__file__).resolve().relative_to(Path.cwd())
        for x in [old, temporal, official]
    ]
    files += [Path("src/main/e2_frozen_slip_tcn/model_v2.py")]
    return {str(p): sha(p) for p in sorted(files) if p.is_file() and p.suffix != ".pyc"}


def reset(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    assert __debug__ and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    assert sys.prefix == "/mnt/kayak-lab/conda_envs/kayak"
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    status = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=name,utilization.gpu,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    free = shutil.disk_usage(".").free
    print(status, free, flush=True)
    name, load, used, available = status.split(",")
    assert int(load) < 30 and int(available) > 4000 and free > 3e9
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert (
        not torch.is_autocast_enabled() and torch.get_default_dtype() == torch.float32
    )
    reset()
    return dict(
        gpu=gpu,
        load=status,
        disk_free=free,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=sys.version,
        executable=sys.executable,
        determinism=torch.are_deterministic_algorithms_enabled(),
    )


def metadata():
    assert sha(MF) == cfg["manifest_sha256"]
    m = read(MF)
    assert m["quality_gate_passed"] and m["sample_rate_hz"] == 100
    assert (
        sha(m["source_manifest"]) == m["source_manifest_sha256"]
        and sha(m["sync_config"]) == m["sync_config_sha256"]
    )
    src = read(m["source_manifest"])
    root = Path("../other/src/slip_kayak_transfer")
    assert (
        sha(root / "prepare_v2.py") == src["builder_code_sha256"]
        and sha(root / "align_video_imu.py") == src["reconstruction_code_sha256"]
    )
    assert [r["athlete_id"] for r in m["sessions"]] == list("甲乙丙丁")
    assert all(
        r["channel_order"] == cfg["input"]
        and r["session_id"].startswith("20260813_")
        and r["annotation_selection_status"] == "frozen_after_audit"
        for r in m["sessions"]
    )
    assert len({r["aligned_npz_sha256"] for r in m["sessions"]}) == 4
    assert (
        cfg["train"] == ["乙", "丙"]
        and cfg["validation"] == "丁"
        and cfg["allowed"] == dict(乙="p02", 丙="p03", 丁="p04")
    )
    return {
        r["athlete_id"]: r for r in m["sessions"] if r["athlete_id"] in cfg["allowed"]
    }


def temporal_scores(y, p, t, idx, seg):
    # Insert an ignored sample at index/segment breaks even if clocks look adjacent.
    cuts = 1 + np.flatnonzero((np.diff(idx) != 1) | (np.diff(seg) != 0))
    a, b, c = [np.insert(z.ravel(), cuts, v) for z, v in [(y, -100), (p, -100), (t, 0)]]
    out = temporal.evaluate(a, b, c)
    seq = official.split_sequences(a, b, c)
    out["ms_tcn"] = {
        str(k): official.segmental_counts(seq, k, "ms-tcn-official")
        for k in official.THRESHOLDS
    }
    return out
