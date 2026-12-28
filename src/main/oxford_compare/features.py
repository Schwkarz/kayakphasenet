"""076. Person-local cache and data-independent checks. Oxford code is unmodified."""
import sys, time, copy
from pathlib import Path

sys.path[:0] = [
    "src/main/slip_depth",
    "src/main/limu_shallow",
    "src/main/other_pretrained_imu",
    "third_party/oxford_harnet5",
]
from protocol import *
from encoders import build, encode, digest
from preprocess import align, starts, GRID
from preflight_other_pretrained_imu import policy
from scipy.signal import resample_poly, firwin
from sslearning.models.accNet import Resnet

PLAN = Path("configs/oxford_compare/protocol.yaml")
LIMU = Path("configs/limu_shallow/protocol.yaml")
UPSTREAM_OX = Path("third_party/oxford_harnet5")
C = yaml.safe_load(PLAN.read_text())
OX = C["oxford"]
FIR = firwin(201, 0.1, window=("kaiser", 5.0))
WT = UPSTREAM_OX / OX["checkpoint"]
HCTR = (0.5 + 2 * np.arange(60)) * 1000 / 30
HRAW = np.arange(120) * 1000 / 30


def source_table():
    files = [
        PLAN,
        LIMU,
        UPSTREAM_OX / "sources.json",
        UPSTREAM_OX / "NOTICE.md",
        UPSTREAM_OX / "sslearning/models/accNet.py",
        Path("src/main/limu_shallow/encoders.py"),
        Path("src/main/limu_shallow/preprocess.py"),
        Path("src/main/phase_loso/nested.py"),
        Path("scripts/plot/plot_phase_loso.py"),
        Path("scripts/train/oxford_queue.py"),
        Path("scripts/train/launch_oxford.py"),
        Path("src/main/oxford_compare/features.py"),
    ]
    return {**sources(), **{str(f): sha(f) for f in files}}


def oxnet(seed, pretrained, dev):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        m = Resnet(
            output_size=2, is_eva=True, epoch_len=5, resnet_version=1
        ).feature_extractor.layer1
    initial = digest(m)
    assert sum(p.numel() for p in m.parameters()) == 83520
    if pretrained:
        assert sha(WT) == OX["sha256"]
        sd = torch.load(WT, weights_only=True, map_location="cpu")
        prefix = "module.feature_extractor.layer1."
        state = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
        m.load_state_dict(state, strict=True)
        assert all(
            torch.equal(v, state[k])
            and v.dtype == state[k].dtype
            and torch.isfinite(v).all()
            for k, v in m.state_dict().items()
        )
        assert digest(m) != initial
    m = m.requires_grad_(False).eval().to(dev)
    assert not any(n.training for n in m.modules()) and not any(
        p.requires_grad for p in m.parameters()
    )
    return m, dict(
        initial=initial,
        before=digest(m),
        pretrained=pretrained,
        keys=len(m.state_dict()),
        seed=seed,
        parameters=83520,
    )


def accel(x):
    assert x.shape[1:] == (400, 6)
    a = resample_poly(
        x[:, :, :3].astype("float64") / 9.81,
        3,
        10,
        axis=1,
        window=FIR,
        padtype="reflect",
    )
    return np.ascontiguousarray(a.transpose(0, 2, 1), dtype=np.float32)


@torch.no_grad()
def synthetic(dev):
    t = np.arange(400) / 100
    a = np.zeros((3, 400, 6))
    a[0, :, 0] = np.sin(2 * np.pi * 2 * t) * 9.81
    a[1, :, 0] = np.sin(2 * np.pi * 25 * t) * 9.81
    a[2, 200, 0] = 9.81
    x = accel(a)
    low = np.max(
        abs(x[0, 0, 10:-10] - np.sin(2 * np.pi * 2 * np.arange(120)[10:-10] / 30))
    )
    high = np.max(abs(x[1, 0, 10:-10]))
    assert (
        low < 0.01 and high < 0.01 and x[2, 0].argmax() == 60 and x.shape == (3, 3, 120)
    )
    times = np.arange(1000) * 10
    times[550:] += 800
    assert starts(times, np.zeros(1000), np.zeros(1000), 200).tolist() == [0, 550]
    assert np.array_equal(align(GRID, GRID), GRID)
    assert np.allclose(
        align(HCTR, HCTR), np.clip(GRID, HCTR[0], HCTR[-1]), atol=1e-3, rtol=0
    )
    assert np.allclose(align(HRAW, HRAW), GRID, atol=1e-3, rtol=0)
    m, info = oxnet(42, True, dev)
    rand, ri = oxnet(42, False, dev)
    assert info["initial"] == ri["before"]
    shapes = {}
    for n in (150, 120):
        z = torch.from_numpy(
            np.random.default_rng(32).normal(size=(3, 3, n)).astype("float32")
        ).to(dev)
        f = m(z)
        g = rand(z)
        reset(555)
        assert (
            f.shape == (3, 64, n // 2)
            and not torch.equal(f, g)
            and torch.equal(f, m(z))
            and torch.equal(g, rand(z))
        )
        shapes[str(n)] = [list(z.shape), list(f.shape)]
    assert digest(m) == info["before"] and digest(rand) == ri["before"]
    return dict(
        status="passed",
        device=dev,
        checkpoint_sha=sha(WT),
        info=info,
        random=ri,
        shapes=shapes,
        low_max_error=float(low),
        high_peak=float(high),
        impulse_index=60,
        last_grid_ms=3955,
        last_feature_center_ms=3950,
        last_clamp_ms=5,
        break_starts=[0, 550],
        repeated_exact=True,
        source=sha(UPSTREAM_OX / "sslearning/models/accNet.py"),
        plan=sha(PLAN),
    )


@torch.no_grad()
def main(folder, pilot):
    env = device()
    check = synthetic("cuda")
    metadata()
    rules = policy()
    assert sha(MF) == C["manifest_sha256"]
    manifest = read(MF)
    assert (
        manifest["included_athletes"] == C["subjects"]
        and manifest["excluded_athletes"] == C["excluded"]
    )
    src = source_table()
    assert src == read(folder / "locked_sources.json")
    for f, h in src.items():
        q = folder / "source" / f
        q.parent.mkdir(exist_ok=True, parents=True)
        if not q.exists():
            shutil.copyfile(f, q)
        assert sha(q) == h
    nets = {}
    info = {}
    nets["H1"], info["H1"] = oxnet(42, True, "cuda")
    for s in [42] if pilot else C["seeds"]:
        nets[f"H2s{s}"], info[f"H2s{s}"] = oxnet(s, False, "cuda")
        if not pilot:
            lc = yaml.safe_load(LIMU.read_text())
            lc["seed"] = s
            nets[f"L4s{s}"], info[f"L4s{s}"] = build("L4", lc)
            assert info[f"L4s{s}"]["depth"] == 1
    assert len({digest(m) for m in nets.values()}) == len(nets)
    files = {}
    timer = time.perf_counter()
    for r in manifest["sessions"]:
        person = r["athlete_id"]
        if pilot and person not in ("乙", "丙", "丁"):
            continue
        path = Path(r["aligned_npz"])
        assert (
            path.resolve()
            == (
                Path("data/derived/aligned_v2")
                / r["session_id"]
                / "aligned_imu_phase.npz"
            ).resolve()
        )
        assert sha(path) == r["aligned_npz_sha256"]
        with np.load(path) as raw:
            a, t, seg = raw["imu"], raw["timestamp_ms"], raw["continuous_segment_id"]
            ph = raw["phase_id"].astype(int)
            y = np.where(raw["valid_supervision"].astype(bool) & (ph > 0), ph - 1, -100)
        assert (
            np.isfinite(a).all()
            and np.isfinite(t).all()
            and (y >= 0).sum() == r["valid_samples"]
        )
        for role, stride in [("train", 200), ("eval", 400)]:
            if pilot and (role == "eval") != (person == "丁"):
                continue
            ix = starts(t, seg, y, stride)[:, None] + np.arange(400)
            ref = old.windows(a, y, t, seg, stride)
            assert np.array_equal(ix[:, 0], ref["start"]) and np.array_equal(
                y[ix], ref["y"]
            )
            assert (np.diff(seg[ix]) == 0).all() and np.allclose(
                np.diff(t[ix]), 10, atol=0.001, rtol=0
            )
            meta = dict(
                idx=ix,
                y=y[ix],
                t=t[ix],
                seg=seg[ix],
                session=r["session_id"],
                subject=person,
            )

            def extract():
                ac = accel(a[ix])
                tx = torch.from_numpy(ac).cuda()
                out = {"H0": align(ac, HRAW)}
                for name, m in nets.items():
                    if name.startswith("H"):
                        out[name] = align(m(tx).cpu().numpy(), HCTR)
                    else:
                        f, c, mask = encode(m, a[ix], t[ix])
                        assert mask.all()
                        out[name] = align(f, c)
                if not pilot:
                    f, c, mask = encode(None, a[ix], t[ix])
                    assert mask.all()
                    out["L0"] = align(f, c)
                return out

            features = extract()
            reset(123)
            again = extract()
            assert all(np.array_equal(f, again[k]) for k, f in features.items())
            assert all(
                not np.array_equal(f, features["H1"])
                for k, f in features.items()
                if k.startswith("H2")
            )
            for name, f in features.items():
                branch = name[:2]
                assert np.isfinite(f).all() and f.shape == (
                    len(ix),
                    dict(H0=3, H1=64, H2=64, L0=6, L4=72)[branch],
                    50,
                )
                keyinfo = dict(
                    branch=branch,
                    person=person,
                    session=r["session_id"],
                    source=sha(path),
                    role=role,
                    stride=stride,
                    starts=ix[:, 0].tolist(),
                    plan=sha(PLAN),
                    code=src,
                    variant=name,
                    model=copy.deepcopy(info.get(name)),
                    weights=sha(WT) if name == "H1" else None,
                )
                key = hashlib.sha256(
                    json.dumps(keyinfo, sort_keys=True).encode()
                ).hexdigest()
                p = folder / "cache" / name / (r["slug"] + "_" + role + ".npz")
                p.parent.mkdir(exist_ok=True, parents=True)
                if p.exists():
                    with np.load(p) as z:
                        assert (
                            str(z["key"]) == key
                            and np.array_equal(f, z["features"])
                            and all(np.array_equal(z[k], v) for k, v in meta.items())
                        )
                else:
                    tmp = p.with_suffix(".partial.npz")
                    np.savez(tmp, features=np.ascontiguousarray(f), **meta, key=key)
                    tmp.rename(p)
                files[f"{name}_{person}_{role}"] = dict(
                    path=str(p),
                    sha=sha(p),
                    key=key,
                    metadata=keyinfo,
                    shape=list(f.shape),
                )
            print("verified", person, role, len(ix), flush=True)
    assert len(files) == (9 if pilot else 72)
    for name, m in nets.items():
        info[name]["after"] = digest(m)
        assert info[name]["after"] == info[name]["before"] and not any(
            n.training for n in m.modules()
        )
    dump(
        folder / "features.json",
        dict(
            status="passed",
            pilot=pilot,
            environment=env,
            manifest=sha(MF),
            plan=sha(PLAN),
            rules=rules,
            synthetic=check,
            repeat_exact=True,
            model=info,
            seconds=time.perf_counter() - timer,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            files=files,
            sources=src,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "check":
        assert metadata() and policy()
        report = synthetic("cpu")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        main(Path(sys.argv[1]), sys.argv[2] == "pilot")
