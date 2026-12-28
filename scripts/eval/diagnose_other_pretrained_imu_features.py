"""Read-only post-pilot check of temporal variation, on the two training people only."""
import sys
from pathlib import Path

sys.path.insert(0, "src/main/other_pretrained_imu")
from protocol import *
from preprocess import align, downsample
from encoders import build
from inputs import guard
from head import FrozenTokenTCN


def time_sensitivity(out, path):
    """Input reversal at the head, without labels, retraining or model selection."""
    x = torch.from_numpy(np.load(out / path)["features"]).cuda()
    head = FrozenTokenTCN(x.shape[1])
    state = torch.load(
        out / "checkpoints/best_val.pt", map_location="cpu", weights_only=True
    )
    head.load_state_dict(state["model_state_dict"])
    head.eval().cuda()

    def probabilities(z):
        return torch.cat([head(b).softmax(1) for b in z.split(16)])

    a, b = probabilities(x), probabilities(x.flip(-1))
    return dict(
        changed_fraction=float((a.argmax(1) != b.argmax(1)).float().mean()),
        mean_abs_probability_change=float((a - b).abs().mean()),
    )


def describe(z):
    # Input is batch,time,channel. Accumulate in float64 to resolve small temporal changes.
    x = z.astype("float64")
    sigma = x.std(1)
    return dict(
        shape=list(x.shape),
        mean_temporal_sd=float(sigma.mean()),
        median_temporal_sd=float(np.median(sigma)),
        mean_sample_sd=float(x.std(0).mean()),
        mean_abs_adjacent=float(np.abs(np.diff(x, axis=1)).mean()),
        windows_exactly_constant=int((np.ptp(x, axis=1) == 0).all(1).sum()),
    )


@torch.no_grad()
def main():
    env = device()
    for line in (CONFIG / "upstream.sha256").read_text().splitlines():
        checksum, name = line.split()
        assert sha(UP / name) == checksum
    sys.path.insert(0, str(UP.resolve()))
    import models, config, utils

    dirs = {read(Path(p) / "config.yaml")["branch"]: Path(p) for p in read(sys.argv[1])}
    spec = config.PretrainModelConfig(**read(UP / "config/limu_bert.json")["base_v1"])
    records = {}
    rows = {p: r for p, r in metadata().items() if p in ("乙", "丙")}
    opens = []
    guard(rows, opens)
    for p, r in rows.items():
        assert sha(r["aligned_npz"]) == r["aligned_npz_sha256"]
        path = "artifacts/" + r["slug"] + ".npz"
        z = np.load(dirs["L0"] / path)
        assert str(z["subject"]) == p
        with np.load(r["aligned_npz"]) as raw:
            x = raw["imu"][z["idx"]]
        # Cross-check unit conversion against the upstream normalizer before filtering.
        official_units = np.stack(
            [utils.Preprocess4Normalization(6)(a.copy().astype("float64")) for a in x]
        )
        manual = x.astype("float64")
        manual[:, :, :3] /= 9.8
        assert np.array_equal(official_units, manual)
        a = downsample(x)
        assert np.array_equal(
            z["features"], align(a.transpose(0, 2, 1), np.arange(80) * 50)
        )
        item = records[p] = dict(units_equal=True, raw20=describe(a))
        item["reverse_features"] = {
            k: time_sensitivity(d, path) for k, d in dirs.items()
        }
        for b in ["L1", "L2"]:
            ours, _ = build(b, cfg)
            reset()
            ref = models.LIMUBertModel4Pretrain(spec, output_embed=True)
            if b == "L1":
                ref.load_state_dict(
                    torch.load(
                        UP / cfg["limu"]["path"], map_location="cpu", weights_only=True
                    ),
                    strict=True,
                )
            else:
                assert all(
                    torch.equal(v, ours.state_dict()[k].cpu())
                    for k, v in ref.transformer.state_dict().items()
                )
            ref.eval().requires_grad_(False).cuda()
            traces = []

            def capture(mod, inputs, output):
                traces.append(output.detach().cpu().numpy())

            ref.transformer.embed.register_forward_hook(capture)
            ref.transformer.norm2.register_forward_hook(capture)
            inp = torch.from_numpy(a).cuda()
            expected = ref(inp)
            error = float((ours(inp) - expected).abs().max())
            assert error < 1e-5 and len(traces) == 5
            aligned = align(traces[-1].transpose(0, 2, 1), np.arange(80) * 50)
            cached = np.load(dirs[b] / path)["features"]
            delta = float(np.abs(aligned - cached).max())
            assert delta < 1e-5
            item[b] = dict(
                official_max_error=error,
                official_to_saved_max_error=delta,
                embed_then_blocks=list(map(describe, traces)),
                aligned=describe(cached.transpose(0, 2, 1)),
            )
    assert set(opens) == {r["aligned_npz"] for r in rows.values()}
    dest = Path(sys.argv[2])
    assert not dest.exists()
    dump(
        dest,
        dict(
            device=env,
            opens=opens,
            records=records,
            script=sha(__file__),
            schedule=sha(sys.argv[1]),
        ),
    )
    print("PASS", dest)


if __name__ == "__main__":
    main()
