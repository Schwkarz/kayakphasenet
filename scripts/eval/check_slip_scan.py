"""Post-fit verification and order perturbation on training windows only."""
import sys, csv
from pathlib import Path

sys.path[:0] = [
    "src/main/slip_depth",
    "src/main/other_pretrained_imu",
    "scripts/aggregate",
]
from protocol import *
from head import FrozenTokenTCN
from report_other_pretrained_imu_pilot import recount


def runs(batch):
    paths = [
        Path(path) for file in sorted(batch.glob("pilot_*.json")) for path in read(file)
    ]
    dirs = {read(p / "metrics.json")["branch"]: p for p in paths}
    assert len(dirs) == len(paths)
    return dirs


@torch.no_grad()
def verify(out, report):
    m = read(out / "metrics.json")
    branch = m["branch"]
    assert m["run_id"] == out.name and read(out / "config.yaml") == dict(
        cfg, branch=branch
    )
    assert sha(out / m["checkpoint"]) == m["checkpoint_sha"]
    state = torch.load(out / m["checkpoint"], weights_only=True, map_location="cpu")
    assert state["epoch"] == m["best_epoch"] and state["config"] == dict(
        cfg, branch=branch
    )
    head = FrozenTokenTCN(768)
    head.load_state_dict(state["model_state_dict"])
    head.eval().cuda()

    def predict(x, bs):
        return torch.cat([head(b).softmax(1).transpose(1, 2) for b in x.split(bs)])

    details = {}
    observed = set(read(out / "artifacts/opens.json"))
    assert observed == {
        str((Path(report["cache"]) / branch / (slug + ".npz")).resolve())
        for slug in cfg["allowed"].values()
    }
    for j, (p, slug) in enumerate(cfg["allowed"].items()):
        path = Path("artifacts") / (slug + ".npz")
        item = report["features"][branch][j]
        assert sha(out / path) == item["feature_file"] and item["subject"] == p
        with np.load(BASE / path) as olddata, np.load(out / path) as z:
            assert str(z["key"]) == item["key"]
            for k in ("subject", "session", "idx", "y", "t", "seg"):
                assert np.array_equal(olddata[k], z[k])
            a = z["features"]
        x = torch.from_numpy(a).cuda()
        assert a.shape == (len(a), 768, 50) and np.isfinite(a).all()
        if p in cfg["train"]:
            prob = predict(x, 16)
            rev = predict(x.flip(-1), 16)
            sd = a.astype("float64").std(2)
            details[p] = dict(
                changed=int((prob.argmax(-1) != rev.argmax(-1)).sum()),
                positions=len(a) * 400,
                prob_change=float((prob - rev).abs().mean()),
                mean_temporal_sd=float(sd.mean()),
                median_temporal_sd=float(np.median(sd)),
                exactly_constant=int((sd == 0).all(1).sum()),
            )
        else:
            assert p == "丁"
            probs = predict(x, 32).cpu().numpy()
            file = "predictions/validation.npz"
            with np.load(out / file) as z, np.load(BASE / file) as ref:
                for k in (
                    "session_id",
                    "subject_id",
                    "sample_index",
                    "timestamp_ms",
                    "valid",
                    "ground_truth",
                    "segment",
                    "split",
                ):
                    assert np.array_equal(z[k], ref[k])
                assert z["valid"].sum() == 17600 and np.array_equal(
                    z["probability"], probs
                )
                assert np.array_equal(z["prediction"], probs.argmax(-1))
                error = recount(z, m)
                vs_b1 = dict(
                    agreement=float(np.mean(ref["prediction"] == z["prediction"])),
                    max_abs_prob=float(np.abs(ref["probability"] - probs).max()),
                )
    meta = read(out / "artifacts/source_sha256.json")
    for f, h in meta.items():
        assert sha(out / "artifacts/source" / f) == h
    return dict(
        status="passed",
        branch=branch,
        path=str(out),
        train=details,
        independent_errors=error,
        vs_b1=vs_b1,
        probability_max_error=0,
        hashes={
            k: sha(out / k)
            for k in [
                "metrics.json",
                "metrics.csv",
                "artifacts/audit.json",
                "artifacts/preflight.json",
                "artifacts/source_sha256.json",
                "predictions/validation.npz",
                "checkpoints/best_val.pt",
                "checkpoints/last.pt",
            ]
        },
    )


if __name__ == "__main__":
    batch, target = map(Path, sys.argv[1:3])
    hw = device()
    dirs = runs(batch)
    report = read(batch / "preflight.json")
    assert report["sources"] == sources()
    for b in sys.argv[3:]:
        dst = target / (b + ".json")
        assert not dst.exists()
        rec = verify(dirs[b], report)
        dump(dst, dict(**rec, device=hw, script=sha(__file__)))
        print(b, "PASS", rec["independent_errors"], rec["vs_b1"], flush=True)
