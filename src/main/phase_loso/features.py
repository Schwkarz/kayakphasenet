"""Build person-local feature files. No labels or inputs are pooled across subjects."""
import sys, time

sys.path[:0] = [
    "src/main/slip_depth",
    "src/main/limu_shallow",
    "src/main/other_pretrained_imu",
]
from protocol import *
from encoders import build, encode, digest
from preprocess import align, starts
from extract import forward, model, policy
from encoders import build as limu_build

PLAN = Path("configs/phase_loso/protocol.yaml")
LIMU = Path("configs/limu_shallow/protocol.yaml")


@torch.no_grad()
def main(folder):
    env = device()
    plan = yaml.safe_load(PLAN.read_text())
    assert sha(MF) == plan["manifest_sha256"] == cfg["manifest_sha256"]
    metadata()
    manifest = read(MF)
    assert (
        manifest["included_athletes"] == plan["subjects"]
        and manifest["excluded_athletes"] == plan["excluded"]
    )
    assert (
        len(
            set(
                cfg["aliases"].get(r["athlete_id"], r["athlete_id"])
                for r in manifest["sessions"]
            )
        )
        == 4
    )
    rules = policy()
    refs = read("configs/phase_seeds/protocol.json")["references"]
    limuc = yaml.safe_load(LIMU.read_text())
    assert (
        limu_build.__module__ == "encoders"
        and "limu_shallow" in sys.modules["encoders"].__file__
    )
    arch = {f: sha(ARCH / f) for f in UPSTREAM}
    assert (
        arch == read(Path(refs["S4"]["run"]) / "artifacts/preflight.json")["upstream"]
    )
    for f in UPSTREAM:
        q = folder / "upstream" / f
        q.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ARCH / f, q)
    net, info = model()
    limo, li = limu_build("L3", limuc)
    assert (
        li["depth"] == 1
        and li["before"]
        == read(Path(refs["L3"]["run"]) / "metrics.json")["encoder"]["before"]
    )
    assert (
        info["before"]
        == read(Path(refs["S4"]["run"]) / "artifacts/preflight.json")["model"]["before"]
    )
    sources_used = sources()
    for f in [
        PLAN,
        LIMU,
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("src/main/limu_shallow/encoders.py"),
        Path("src/main/limu_shallow/preprocess.py"),
        Path("configs/phase_seeds/protocol.json"),
    ]:
        sources_used[str(f)] = sha(f)
    for f, h in sources_used.items():
        q = folder / "source" / f
        q.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f, q)
        assert sha(q) == h

    def slip(x):
        return np.concatenate(
            [forward(net, x[j : j + 16])[0][[4, 8, 12]] for j in range(0, len(x), 16)],
            axis=1,
        )

    def limu(x, t):
        z, c, mask = encode(limo, x, t)
        assert mask.all()
        return align(z, c)

    test = np.random.default_rng(555).normal(size=(3, 400, 6)).astype("float32")
    stamps = np.tile(np.arange(400) * 10, (3, 1))
    z, u = slip(test.transpose(0, 2, 1).copy()), limu(test, stamps)
    reset(556)
    assert np.array_equal(z, slip(test.transpose(0, 2, 1).copy())) and np.array_equal(
        u, limu(test, stamps)
    )
    files = {}
    tic = time.perf_counter()
    for r in manifest["sessions"]:
        person = r["athlete_id"]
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
            ix = starts(t, seg, y, stride)[:, None] + np.arange(400)
            raw = old.windows(a, y, t, seg, stride)
            assert np.array_equal(ix[:, 0], raw["start"]) and np.array_equal(
                y[ix], raw["y"]
            )
            assert (np.diff(seg[ix]) == 0).all() and np.allclose(
                np.diff(t[ix]), 10, atol=0.001, rtol=0
            )
            feats = dict(zip(["S4", "S8", "S12"], slip(raw["x"])))
            feats["L3"] = limu(a[ix], t[ix])
            reset(100)
            assert np.array_equal(
                slip(raw["x"][:16]),
                np.stack([feats[k][:16] for k in ["S4", "S8", "S12"]]),
            )
            assert np.array_equal(limu(a[ix], t[ix]), feats["L3"])
            meta = dict(
                idx=ix,
                y=y[ix],
                t=t[ix],
                seg=seg[ix],
                session=r["session_id"],
                subject=person,
            )
            for b, f in feats.items():
                assert np.isfinite(f).all() and f.shape == (
                    len(ix),
                    72 if b == "L3" else 768,
                    50,
                )
                prior = (
                    person in ["乙", "丙"]
                    and role == "train"
                    or person == "丁"
                    and role == "eval"
                )
                if prior:
                    with np.load(
                        Path(refs[b]["run"]) / "artifacts" / (r["slug"] + ".npz")
                    ) as ref:
                        assert all(
                            np.array_equal(ref[k], v) for k, v in meta.items()
                        ) and np.array_equal(f, ref["features"]), (b, person)
                keyinfo = dict(
                    branch=b,
                    person=person,
                    session=r["session_id"],
                    source=sha(path),
                    role=role,
                    stride=stride,
                    starts=ix[:, 0].tolist(),
                    plan=sha(PLAN),
                    code=sources_used,
                    weights=limuc["limu"]["sha256"]
                    if b == "L3"
                    else cfg["slip"]["sha256"],
                    upstream=arch,
                )
                key = hashlib.sha256(
                    json.dumps(keyinfo, sort_keys=True).encode()
                ).hexdigest()
                p = folder / "cache" / b / (r["slug"] + "_" + role + ".npz")
                p.parent.mkdir(exist_ok=True, parents=True)
                assert not p.exists()
                np.savez(p, features=np.ascontiguousarray(f), **meta, key=key)
                files[f"{b}_{person}_{role}"] = dict(
                    path=str(p),
                    sha=sha(p),
                    key=key,
                    metadata=keyinfo,
                    matched_development=prior,
                    shape=list(f.shape),
                )
            print("verified", r["slug"], role, len(ix), flush=True)
    info["after"] = digest(net)
    li["after"] = digest(limo)
    assert info["after"] == info["before"] and li["after"] == li["before"]
    assert len({q["key"] for q in files.values()}) == 32
    dump(
        folder / "features.json",
        dict(
            status="passed",
            environment=env,
            manifest=sha(MF),
            plan=sha(PLAN),
            rules=rules,
            synthetic=True,
            repeat_exact=True,
            model=info,
            limu=li,
            seconds=time.perf_counter() - tic,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            files=files,
            sources=sources_used,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
