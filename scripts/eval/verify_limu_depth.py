"""Separate replay, upstream compatibility and train-only sensitivity for P1.5."""
import sys
from pathlib import Path

sys.path[:0] = [
    "src/main/limu_shallow",
    "src/main/other_pretrained_imu",
    "scripts/aggregate",
]
from protocol import *
from encoders import build, digest
from inputs import guard
from preprocess import align, downsample
from head import FrozenTokenTCN
from audit_other_pretrained_imu import audit
from diagnose_other_pretrained_imu_features import describe
from report_other_pretrained_imu_pilot import recount

REFERENCE = Path("experiments/other_pretrained_imu/20261218/pilot_161229_492330.json")


def schedule(folder):
    files = sorted(folder.glob("pilot_*_L?.json"))
    assert len(files) == 4
    paths = [Path(p) for f in files for p in read(f)]
    paths.sort(key=lambda p: read(p / "metrics.json")["branch"])
    dirs = {read(p / "metrics.json")["branch"]: p for p in paths}
    assert list(dirs) == list(cfg["depth"])
    return dirs


def compare(dirs):
    metrics = {b: read(p / "metrics.json") for b, p in dirs.items()}
    longest = max(metrics.values(), key=lambda m: m["epochs"])["orders"]
    checks = {}
    keys = set()
    for b, p in dirs.items():
        m = metrics[b]
        assert m["run_id"] == p.name and m["checkpoint_sha"] == sha(p / m["checkpoint"])
        assert (
            m["weights"] == metrics["B1"]["weights"]
            and m["orders"] == longest[: m["epochs"]]
        )
        assert m["probe"]["restored_next_step_exact"]
        if b in cfg["depth"]:
            assert read(p / "config.yaml") == dict(cfg, branch=b)
            assert read(p / "artifacts/preflight.json")["sources"] == sources()
            assert m["initial"] == metrics["L1"]["initial"]
            initial = metrics["L1" if b in cfg["pretrained"] else "L2"]["encoder"][
                "before"
            ]
            assert m["encoder"]["depth"] == cfg["depth"][b]
            assert m["encoder"]["before"] == initial == m["encoder"]["after"]
            assert audit(p) == read(p / "artifacts/audit.json")
        for s in ["p02", "p03", "p04"]:
            path = "artifacts/" + s + ".npz"
            with np.load(dirs["B1"] / path) as ref, np.load(p / path) as z:
                for k in ("subject", "session", "idx", "y", "t", "seg"):
                    assert np.array_equal(z[k], ref[k])
                assert str(z["key"]) not in keys
                keys.add(str(z["key"]))
        path = "predictions/validation.npz"
        with np.load(dirs["B1"] / path) as ref, np.load(p / path) as z:
            for k in (
                "subject_id",
                "session_id",
                "sample_index",
                "timestamp_ms",
                "segment",
                "valid",
                "ground_truth",
                "split",
            ):
                assert np.array_equal(z[k], ref[k])
            assert z["valid"].sum() == 17600
            errors = recount(z, m)
        checks[b] = dict(
            errors=errors,
            score_hash=read(p / "artifacts/audit.json")["ids_hash"],
            hashes={
                k: sha(p / k)
                for k in [
                    path,
                    m["checkpoint"],
                    "metrics.json",
                    "metrics.csv",
                    "artifacts/inputs.json",
                    "artifacts/audit.json",
                ]
            },
        )
        print("verified", b, p, errors, flush=True)
    assert len({x["score_hash"] for x in checks.values()}) == 1
    differences = {}
    for a, b in [("L3", "L4"), ("L5", "L6"), ("L3", "L5"), ("L4", "L6")]:
        for s in ("p02", "p03", "p04"):
            f = "artifacts/" + s + ".npz"
            with np.load(dirs[a] / f) as x, np.load(dirs[b] / f) as y:
                delta = float(np.abs(x["features"] - y["features"]).max())
                assert delta > 0
                differences[a + "-" + b + "_" + s] = delta
    return dict(
        checks=checks,
        unique_keys=len(keys),
        features_max_abs_difference=differences,
        matched_orders=True,
        matched_ids=True,
    )


@torch.no_grad()
def sensitivity(dirs):
    sys.path.insert(0, str(UP.resolve()))
    import models, config

    spec = config.PretrainModelConfig(**read(UP / "config/limu_bert.json")["base_v1"])
    rows = {k: v for k, v in metadata().items() if k in cfg["train"]}
    opened = []
    guard(rows, opened)
    evidence = {}
    for person, r in rows.items():
        assert sha(r["aligned_npz"]) == r["aligned_npz_sha256"]
        f = "artifacts/" + r["slug"] + ".npz"
        with np.load(dirs["L0"] / f) as z, np.load(r["aligned_npz"]) as raw:
            assert str(z["subject"]) == person
            x = downsample(raw["imu"][z["idx"]])
            centers = np.arange(80) * 50
            assert np.array_equal(align(x.transpose(0, 2, 1), centers), z["features"])
        results = evidence[person] = {}
        for b in cfg["depth"]:
            model, info = build(b, cfg)
            reset()
            ref = models.LIMUBertModel4Pretrain(spec, output_embed=True)
            if b in cfg["pretrained"]:
                ref.load_state_dict(
                    torch.load(
                        UP / cfg["limu"]["path"], map_location="cpu", weights_only=True
                    ),
                    strict=True,
                )
            assert digest(ref.transformer) == info["before"]
            captures = []
            ref.transformer.norm2.register_forward_hook(
                lambda mod, args, z: captures.append(z)
            )
            inp = torch.from_numpy(x).cuda()
            ref.eval().requires_grad_(False).cuda()(inp)
            expected = captures[cfg["depth"][b] - 1]
            assert torch.equal(model(inp), expected)
            aligned = align(expected.cpu().numpy().transpose(0, 2, 1), centers)
            with np.load(dirs[b] / f) as z:
                assert np.array_equal(aligned, z["features"])
            head = FrozenTokenTCN(72)
            state = torch.load(
                dirs[b] / "checkpoints/best_val.pt",
                weights_only=True,
                map_location="cpu",
            )
            head.load_state_dict(state["model_state_dict"])
            head.eval().cuda()

            def prob(z):
                return torch.cat([head(part).softmax(1) for part in z.split(16)])

            xx = torch.from_numpy(np.ascontiguousarray(aligned)).cuda()
            base = prob(xx)

            def effect(other):
                return dict(
                    changed=int((base.argmax(1) != other.argmax(1)).sum()),
                    positions=base.shape[0] * 400,
                    mean_abs_prob=float((base - other).abs().mean()),
                )

            # Extra specificity check: keep positional embeddings in place while reversing IMU.
            rev = align(model(inp.flip(1)).cpu().numpy().transpose(0, 2, 1), centers)
            results[b] = dict(
                upstream_and_cached_exact=True,
                aligned=describe(aligned.transpose(0, 2, 1)),
                feature_reversal=effect(prob(xx.flip(-1))),
                imu_reversal=effect(
                    prob(torch.from_numpy(np.ascontiguousarray(rev)).cuda())
                ),
            )
            print(person, b, results[b], flush=True)
    assert set(opened) == {r["aligned_npz"] for r in rows.values()}
    return dict(people=evidence, opens=opened)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    output = Path(sys.argv[2])
    assert not output.exists()
    hw = device()
    assert read(folder / "preflight.json")["sources"] == sources()
    dirs = {read(Path(p) / "metrics.json")["branch"]: Path(p) for p in read(REFERENCE)}
    dirs.update(schedule(folder))
    paired = compare(dirs)
    diagnostics = sensitivity(dirs)
    dump(
        output,
        dict(
            status="passed",
            device=hw,
            paths={b: str(p) for b, p in dirs.items()},
            paired=paired,
            diagnostics=diagnostics,
            script=sha(__file__),
        ),
    )
    print("PASS", output)
