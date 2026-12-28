"""One frozen GPU pass, all taps. Only train observations are used for sensitivity."""
import sys, time, importlib.metadata

sys.path.insert(1, "src/main/other_pretrained_imu")
from protocol import *
from encoders import digest
from preprocess import starts
from head import FrozenTokenTCN
from preflight_other_pretrained_imu import policy


def model():
    sys.path.insert(0, str(ARCH.resolve()))
    from model_factory.ts_transformer import SensorTransformerModel

    params = yaml.safe_load((ARCH / UPSTREAM[-1]).read_text())
    assert params["depth"] == 12 and params["channel_attn_type"] == "all_attn"
    net = SensorTransformerModel(**params)
    p = ARCH / "ckpt" / cfg["slip"]["file"]
    assert sha(p) == cfg["slip"]["sha256"]
    state = torch.load(p, mmap=True, map_location="cpu", weights_only=True)["model"]
    sd = {
        k[len("sensor_encoder.") :]: v
        for k, v in state.items()
        if k.startswith("sensor_encoder.")
    }
    net.load_state_dict(sd, strict=True)
    assert all(
        torch.equal(v, sd[k]) and v.dtype == sd[k].dtype
        for k, v in net.state_dict().items()
    )
    net.requires_grad_(False).eval().cuda()
    assert not any(m.training for m in net.modules())
    return net, dict(
        config=params,
        weights_sha=cfg["slip"]["sha256"],
        keys={k: list(v.shape) for k, v in sd.items()},
        excluded_non_sensor_keys=len(state) - len(sd),
        parameters=sum(p.numel() for p in net.parameters()),
        before=digest(net),
    )


def allow(rows, log, folder):
    allowed = {Path(r["aligned_npz"]).resolve() for r in rows.values()}
    allowed.update(
        (BASE / "artifacts" / (r["slug"] + ".npz")).resolve() for r in rows.values()
    )
    allowed.add((BASE / "predictions/validation.npz").resolve())

    def hook(event, args):
        if (
            event == "open"
            and isinstance(args[0], str)
            and args[0].endswith((".npy", ".npz", ".jsonl"))
        ):
            p = Path(args[0]).resolve()
            if (
                p.parent.parent == (folder / "features").resolve()
                and p.parent.name in cfg["branches"]
                and p.stem in cfg["allowed"].values()
            ):
                return
            if p not in allowed:
                raise PermissionError(p)
            log.append(str(p))

    sys.addaudithook(hook)


def raw(r):
    xfile = Path(r["aligned_npz"])
    assert (
        xfile.resolve()
        == (
            Path("data/derived/aligned_v2") / r["session_id"] / "aligned_imu_phase.npz"
        ).resolve()
    )
    assert sha(xfile) == r["aligned_npz_sha256"]
    with np.load(xfile) as z:
        x, t, seg = z["imu"], z["timestamp_ms"], z["continuous_segment_id"]
        ph = z["phase_id"].astype(int)
        y = np.where(z["valid_supervision"].astype(bool) & (ph > 0), ph - 1, -100)
    assert (
        np.isfinite(x).all()
        and np.isfinite(t).all()
        and (y >= 0).sum() == r["valid_samples"]
    )
    stride = 400 if r["athlete_id"] == "丁" else 200
    ix = starts(t, seg, y, stride)[:, None] + np.arange(400)
    assert np.all(seg[ix] == seg[ix[:, :1]]) and np.allclose(
        np.diff(t[ix]), 10, rtol=0, atol=0.001
    )
    ref = old.windows(x, y, t, seg, stride)
    assert np.array_equal(ref["start"], ix[:, 0]) and np.array_equal(ref["y"], y[ix])
    return ref["x"], dict(
        y=y[ix],
        idx=ix,
        t=t[ix],
        seg=seg[ix],
        session=r["session_id"],
        subject=r["athlete_id"],
    )


def forward(net, x):
    # Identical to prepare_patches for finite fully observed 400-point windows, no padding.
    n = len(x)
    a = torch.from_numpy(x / (np.mean(np.abs(x), axis=2, keepdims=True) + 1e-6)).cuda()
    assert a.shape == (n, 6, 400) and a.dtype == torch.float32
    time_index = (torch.arange(1, 401, dtype=torch.float32) / 401).cuda().expand_as(a)

    def pack(z):
        return [list(row.unbind()) for row in z.reshape(n, 6, 50, 8).unbind()]

    args = [pack(v) for v in [a, torch.ones_like(a, dtype=torch.bool), time_index]]
    outputs = []
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(14)]

    def capture(mod, args, result):
        outputs.append(result)
        marks[len(outputs)].record()

    hooks = [m.register_forward_hook(capture) for m in [net.patch_embed, *net.blocks]]
    try:
        marks[0].record()
        final, mask = net(*args)
    finally:
        for h in hooks:
            h.remove()
    assert mask.all() and len(outputs) == 13 and final.shape == (n, 300, 768)
    assert outputs[0].shape == (n * 6, 50, 768)
    assert all(z.shape == final.shape for z in outputs[1:])
    assert torch.equal(net.norm(outputs[-1]), final)
    layers = torch.stack(
        [
            net.norm(z.reshape(n, 300, 768)).reshape(n, 6, 50, 768).mean(1)
            for z in outputs
        ]
    )
    assert (
        torch.equal(layers[-1], final.reshape(n, 6, 50, 768).mean(1))
        and torch.isfinite(layers).all()
    )
    result = layers.transpose(2, 3).contiguous().cpu().numpy()
    return result, [marks[0].elapsed_time(m) for m in marks[1:]]


@torch.no_grad()
def main(folder):
    env = device()
    start = time.perf_counter()
    assert list(cfg["branches"]) == [f"S{i}" for i in range(13)]
    prior = read(BASE / "artifacts/preflight.json")
    assert all(sha(k) == h for k, h in prior["sources"].items())
    old_cfg = read(BASE / "config.yaml")
    assert all(
        cfg[k] == v
        for k, v in old_cfg.items()
        if k in cfg and k not in ("branches", "scope", "decision", "preprocess")
    )
    arch = {f: sha(ARCH / f) for f in UPSTREAM}
    for f in UPSTREAM:
        q = folder / "upstream" / f
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ARCH / f, q)
    assert sha(CACHE / "manifest.json") == cfg["cache_manifest_sha256"]
    assert arch[UPSTREAM[0]] == read(CACHE / "manifest.json")["attention_source_sha256"]
    for file, h in sources().items():
        q = folder / "source" / file
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, q)
        assert sha(q) == h
    rules = policy()
    net, info = model()
    print("strict load", info["parameters"], len(info["keys"]), flush=True)
    a = np.random.default_rng(42).normal(size=(2, 6, 400)).astype("float32")
    u, _ = forward(net, a)
    reset(777)
    v, _ = forward(net, a)
    assert np.array_equal(u, v)
    assert all(not np.array_equal(u[i], u[j]) for i in range(13) for j in range(i))
    print("synthetic PASS", u.shape, flush=True)
    rows = metadata()
    opened = []
    allow(rows, opened, folder)
    baseline = read(BASE / "metrics.json")
    assert sha(BASE / baseline["checkpoint"]) == baseline["checkpoint_sha"]
    head = FrozenTokenTCN(768)
    head.load_state_dict(
        torch.load(
            BASE / baseline["checkpoint"], map_location="cpu", weights_only=True
        )["model_state_dict"]
    )
    head.eval().cuda()
    checks = {}
    records = {s: [] for s in cfg["branches"]}
    timings = []
    cache = folder / "features"
    for s in records:
        (cache / s).mkdir(parents=True)
    batch = cfg["feature_batch"]
    for person, r in rows.items():
        x, meta = raw(r)
        slug = r["slug"]
        assert slug == cfg["allowed"][person]
        refpath = BASE / "artifacts" / (slug + ".npz")
        item = next(
            o for o in read(BASE / "artifacts/inputs.json") if o["subject"] == person
        )
        assert (
            sha(refpath) == item["feature_file"]
            and item["source"] == r["aligned_npz_sha256"]
        )
        with np.load(refpath) as ref:
            assert all(np.array_equal(ref[k], v) for k, v in meta.items())
            cpu = ref["features"]
        then = time.perf_counter()
        parts = []
        for i in range(0, len(x), batch):
            z, ms = forward(net, x[i : i + batch])
            if len(x[i : i + batch]) == batch:
                timings.append(ms)
            parts.append(z)
        taps = np.concatenate(parts, axis=1)
        elapsed = time.perf_counter() - then
        del parts
        reset(233)
        assert np.array_equal(forward(net, x[:batch])[0], taps[:, :batch])
        diff = taps[-1] - cpu
        comparison = checks[person] = dict(
            relative_l2=float(np.linalg.norm(diff) / np.linalg.norm(cpu)),
            max_abs=float(np.max(abs(diff))),
            windows=len(x),
            seconds=elapsed,
            repeat_exact=True,
        )
        if person == "丁":
            probs = (
                torch.cat(
                    [
                        head(b).softmax(1).transpose(1, 2)
                        for b in torch.from_numpy(taps[-1].copy()).cuda().split(32)
                    ]
                )
                .cpu()
                .numpy()
            )
            with np.load(BASE / "predictions/validation.npz") as z:
                comparison.update(
                    fixed_head_agreement=float(
                        np.mean(probs.argmax(-1) == z["prediction"])
                    ),
                    probability_max_error=float(np.max(abs(probs - z["probability"]))),
                )
        print(person, comparison, flush=True)
        assert (
            comparison["relative_l2"] < 0.001
            and comparison.get("fixed_head_agreement", 1) > 0.999
        )
        for i, s in enumerate(records):
            provenance = dict(
                subject=person,
                role=item["role"],
                session=r["session_id"],
                source=r["aligned_npz_sha256"],
                starts=meta["idx"][:, 0].tolist(),
                branch=s,
                protocol=sha(CONFIG / "protocol.yaml"),
                code=sha(__file__),
                weights=info["weights_sha"],
                model=arch,
            )
            key = hashlib.sha256(
                json.dumps(provenance, sort_keys=True).encode()
            ).hexdigest()
            file = cache / s / (slug + ".npz")
            np.savez(file, **meta, features=taps[i], key=key)
            records[s].append(
                dict(
                    **provenance,
                    key=key,
                    feature_file=sha(file),
                    shape=list(taps[i].shape),
                )
            )
        del taps
    info["after"] = digest(net)
    assert (
        info["after"] == info["before"]
        and not net.training
        and not any(p.requires_grad for p in net.parameters())
    )
    env["dependencies"] = {
        k: importlib.metadata.version(k)
        for k in [
            "torch",
            "transformers",
            "einops",
            "scipy",
            "numpy",
            "pyyaml",
            "scikit-learn",
        ]
    }
    report = dict(
        status="passed",
        device=env,
        policy=rules,
        synthetic_repeat=True,
        model=info,
        upstream=arch,
        sources=sources(),
        allowed=list(rows),
        opens=opened,
        comparison=checks,
        features=records,
        cache=str(cache),
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        prefix_batch_ms=timings,
        elapsed_s=time.perf_counter() - start,
    )
    dump(folder / "preflight.json", report)
    print("PASS", folder, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
