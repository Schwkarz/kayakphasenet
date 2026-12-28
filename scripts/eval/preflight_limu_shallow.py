"""Check both shallow outputs against the pinned full official forward pass."""
import sys

sys.path[:0] = ["src/main/limu_shallow", "src/main/other_pretrained_imu"]
from protocol import *
from encoders import build, digest
from preprocess import align
from preflight_other_pretrained_imu import policy


@torch.no_grad()
def main():
    hw = device()
    old_report = read("experiments/other_pretrained_imu/20261218/p0_161213.json")
    assert old_report["status"] == "passed"
    assert all(sha(k) == h for k, h in old_report["sources"].items())
    assert sha(HERE / "preprocess.py") == sha(
        "src/main/other_pretrained_imu/preprocess.py"
    )
    base = yaml.safe_load(
        Path("configs/other_pretrained_imu/protocol.yaml").read_text()
    )
    assert all(cfg[k] == v for k, v in base.items() if k not in ("branches", "scope"))
    assert cfg["depth"] == dict(L3=1, L4=1, L5=2, L6=2) and cfg["pretrained"] == [
        "L3",
        "L5",
    ]
    assert list(cfg["branches"]) == list(cfg["depth"])
    sys.path.insert(0, str(UP.resolve()))
    import config, models

    spec = config.PretrainModelConfig(**read(UP / "config/limu_bert.json")["base_v1"])
    reset()
    probes = {n: torch.randn(3, n, 6, device="cuda") for n in (120, 80)}
    tests = {}
    saved = {}
    for branch, depth in cfg["depth"].items():
        model, info = build(branch, cfg)
        reset()
        ref = models.LIMUBertModel4Pretrain(spec, output_embed=True)
        if branch in cfg["pretrained"]:
            ref.load_state_dict(
                torch.load(
                    UP / cfg["limu"]["path"], weights_only=True, map_location="cpu"
                ),
                strict=True,
            )
        assert digest(ref.transformer) == info["before"]
        ref.eval().requires_grad_(False).cuda()
        traces = []
        ref.transformer.norm2.register_forward_hook(
            lambda mod, args, z: traces.append(z)
        )
        lengths = {}
        for n, x in probes.items():
            traces.clear()
            ref(x)
            assert len(traces) == 4
            model.train()
            shapes = []
            z = model(x, shapes)
            assert len(shapes) == depth + 1 and z.shape == (3, n, 72)
            assert (
                not model.training
                and not z.requires_grad
                and not any(p.requires_grad for p in model.parameters())
            )
            diff = float((traces[depth - 1] - z).abs().max())
            reset(777)
            assert torch.equal(model(x), z) and diff == 0
            assert float(z.std(1).mean()) > 0 and not torch.equal(z, traces[3])
            lengths[n] = dict(trace=shapes, max_abs_error=diff, repeat_exact=True)
            if n == 80:
                saved[branch] = align(
                    z.cpu().numpy().transpose(0, 2, 1), np.arange(80) * 50
                )
                assert saved[branch].shape == (3, 72, 50)
        assert digest(model) == info["before"]
        tests[branch] = dict(encoder=info, probes=lengths)
        print(branch, lengths, flush=True)
    for a in saved:
        for b in saved:
            if a != b:
                assert not np.array_equal(saved[a], saved[b])
    assert tests["L3"]["encoder"]["before"] == tests["L5"]["encoder"]["before"]
    assert (
        tests["L4"]["encoder"]["before"]
        == tests["L6"]["encoder"]["before"]
        == tests["L3"]["encoder"]["initial"]
    )
    target = Path(sys.argv[1])
    assert not target.exists()
    dump(
        target,
        dict(
            status="passed",
            device=hw,
            depth=cfg["depth"],
            allowed=list(metadata()),
            policy=policy(),
            tests=tests,
            sources=sources(),
        ),
    )
    print("PASS", target)


if __name__ == "__main__":
    main()
