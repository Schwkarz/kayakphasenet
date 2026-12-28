"""Replay saved heads and check temporal and point metrics from validation files."""
import sys, csv
from pathlib import Path

sys.path[:0] = [
    "src/main/phase_seeds",
    "src/main/slip_depth",
    "src/main/other_pretrained_imu",
]
from protocol import *
from head import FrozenTokenTCN
from encoders import digest, build, encode
from preprocess import align


def audit(out):
    m = read(out / "metrics.json")
    history = list(csv.DictReader((out / "metrics.csv").open()))
    assert (
        len(history) == m["epochs"]
        and abs(max(float(r["macro_f1"]) for r in history) - m["macro_f1"]) <= 1e-6
    )
    assert sha(out / m["checkpoint"]) == m["checkpoint_sha"]
    last = torch.load(
        out / "checkpoints/last.pt", weights_only=True, map_location="cpu"
    )
    assert last["seed"] == last["config"]["seed"] == m["seed"]
    assert last["epoch"] == len(history) == last["scheduler_state_dict"]["last_epoch"]
    assert last["global_step"] == int(history[-1]["global_step"])
    del last
    state = torch.load(out / m["checkpoint"], weights_only=True, map_location="cpu")
    assert (
        state["epoch"] == m["best_epoch"] and state["config"]["branch"] == m["branch"]
    )
    assert state["config"]["seed"] == state["seed"] == m["seed"]
    head = FrozenTokenTCN(m["dimension"])
    head.load_state_dict(state["model_state_dict"])
    head.eval().cuda()
    paths = read(out / "artifacts/opens.json")
    rows = metadata()
    inputs = read(out / "artifacts/inputs.json")
    assert [i["subject"] for i in inputs] == ["乙", "丙", "丁"]
    expected = set()
    for item in inputs:
        person = item["subject"]
        r = rows[person]
        report = read(out / "artifacts/preflight.json")
        assert item["branch"] == m["branch"] and report["status"] == "passed"
        expected.add(str((Path(report["cache"]) / (r["slug"] + ".npz")).resolve()))
        assert (
            item["source"] == r["aligned_npz_sha256"]
            and item["session"] == r["session_id"]
        )
        assert item["feature_file"] == sha(out / "artifacts" / (r["slug"] + ".npz"))
    assert set(paths) == expected
    with np.load(out / "artifacts/li.npz") as z:
        vx = torch.from_numpy(z["features"]).cuda()
        with torch.inference_mode():
            probs = (
                torch.cat([head(b).softmax(1).transpose(1, 2) for b in vx.split(32)])
                .cpu()
                .numpy()
            )
        with np.load(out / "predictions/validation.npz") as a:
            assert (
                str(a["run_id"]) == out.name
                and str(a["subject_id"]) == "丁"
                and str(a["session_id"]) == rows["丁"]["session_id"]
                and str(a["split"]) == "validation"
            )
            y, p, t, i, g = [
                a[k]
                for k in (
                    "ground_truth",
                    "prediction",
                    "timestamp_ms",
                    "sample_index",
                    "segment",
                )
            ]
            assert all(
                np.array_equal(z[k], v)
                for k, v in zip(("y", "idx", "t", "seg"), (y, i, t, g))
            )
            assert len(np.unique(i)) == i.size and np.array_equal(a["valid"], y >= 0)
            assert (
                np.array_equal(probs, a["probability"])
                and np.array_equal(probs.argmax(-1), p)
                and np.allclose(probs.sum(-1), 1)
            )
    valid = y >= 0
    mat = np.bincount((4 * y[valid] + p[valid]).astype(int), minlength=16).reshape(4, 4)
    f = 2 * mat.diagonal() / np.maximum(1, mat.sum(0) + mat.sum(1))
    err = abs(float(f.mean()) - m["macro_f1"])
    assert err < 1e-12 and mat.tolist() == m["confusion_matrix"]
    assert np.allclose(
        f, [m["per_class"][k]["f1"] for k in temporal.PHASES], atol=1e-12, rtol=0
    )
    ts = temporal_scores(y, p, t, i.ravel(), g.ravel())
    assert ts == m["temporal"] and ts["valid_samples"] == m["support"]
    seq = official.split_sequences(y, p, t)
    if len(seq) == ts["sequences"]:
        for level in official.THRESHOLDS:
            assert (
                abs(
                    official.segmental_counts(seq, level, "project-v2")["f1"]
                    - ts["segmental"][f"f1_at_{int(100*level)}"]["f1"]
                )
                < 1e-10
            )
    return dict(
        status="passed",
        macro_error=err,
        probability_max_error=0,
        temporal_exact=True,
        scored=m["support"],
        ids_hash=hashlib.sha256(
            rows["丁"]["session_id"].encode() + i[valid].tobytes()
        ).hexdigest(),
    )


if __name__ == "__main__":
    device()
    for path in sys.argv[1:]:
        print(path, audit(Path(path)))
