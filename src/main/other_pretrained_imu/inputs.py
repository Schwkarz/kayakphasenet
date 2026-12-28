"""Filter the signed metadata before opening any arrays. No generic loader."""
from protocol import *
from encoders import encode, digest
from preprocess import align, GRID, starts
from time import perf_counter as clock


def guard(rows, log):
    allowed = {Path(r["aligned_npz"]).resolve() for r in rows.values()}
    allowed.update(
        (CACHE / (s + ("_eval" if p == "丁" else "_train") + ".npz")).resolve()
        for p, s in cfg["allowed"].items()
    )

    def check(event, args):
        if event != "open" or not isinstance(args[0], str):
            return
        name = args[0]
        if name.endswith((".npz", ".npy", ".jsonl")):
            path = Path(name).resolve()
            if Path.cwd() / "runs" in path.parents and "otherimu_" in str(path):
                return
            if path not in allowed:
                raise PermissionError(name)
            log.append(str(path))

    sys.addaudithook(check)


def prepare(branch, model, rows, out):
    datasets = []
    evidence = []
    cm = read(CACHE / "manifest.json")
    assert sha(CACHE / "manifest.json") == cfg["cache_manifest_sha256"]
    for person, r in rows.items():
        train = person in cfg["train"]
        role = "train" if train else "eval"
        file = Path(r["aligned_npz"])
        assert (
            file.resolve()
            == (
                Path("data/derived/aligned_v2")
                / r["session_id"]
                / "aligned_imu_phase.npz"
            ).resolve()
        )
        assert (
            r["slug"] == cfg["allowed"][person] and sha(file) == r["aligned_npz_sha256"]
        )
        with np.load(file, allow_pickle=False) as z:
            x, t, seg = z["imu"], z["timestamp_ms"], z["continuous_segment_id"]
            phase = z["phase_id"].astype(int)
            y = np.where(
                z["valid_supervision"].astype(bool) & (phase > 0), phase - 1, -100
            )
        assert (
            np.isfinite(x).all()
            and np.isfinite(t).all()
            and y.max() == 3
            and (y >= 0).sum() == r["valid_samples"]
        )
        stride = 200 if train else 400
        start = starts(t, seg, y, stride)
        idx = start[:, None] + np.arange(400)
        ref = old.windows(x, y, t, seg, stride)
        assert np.array_equal(ref["start"], start) and np.array_equal(ref["y"], y[idx])
        assert (seg[idx] == seg[start, None]).all()
        provenance = dict(
            subject=person,
            session=r["session_id"],
            role=role,
            source=sha(file),
            starts=start.tolist(),
            branch=branch,
            protocol=sha(CONFIG / "protocol.yaml"),
            code=sha(HERE / "preprocess.py"),
            adapter=sha(HERE / "encoders.py"),
            encoder=digest(model) if model else None,
        )
        if branch == "B1":
            item = cm["files"][r["slug"] + "_" + role]
            assert item["source_npz_sha256"] == sha(file)
            assert sha(item["path"]) == item["sha256"]
            provenance.update(cache=item["sha256"], source_model=cfg["slip"]["sha256"])
        then = clock()
        if branch == "B1":
            with np.load(item["path"], allow_pickle=False) as z:
                assert all(np.array_equal(z[k], ref[k]) for k in ("t", "start", "y"))
                features = align(z["x"], GRID)
                assert features.shape == (len(start), 768, 50)
        else:
            f, c, mask = encode(model, x[idx], t[idx])
            assert mask.all()
            features = align(f, c)
        elapsed = clock() - then
        if branch != "B1":
            reset(991)
            again = encode(model, x[idx], t[idx])[0]
            assert np.array_equal(again, f)
        assert np.isfinite(features).all() and features.shape[-1] == 50
        key = hashlib.sha256(
            json.dumps(provenance, sort_keys=True).encode()
        ).hexdigest()
        pack = dict(
            features=np.ascontiguousarray(features),
            y=y[idx],
            idx=idx,
            t=t[idx],
            seg=seg[idx],
            session=r["session_id"],
            subject=person,
            key=key,
        )
        path = out / "artifacts" / (r["slug"] + ".npz")
        np.savez(path, **pack)
        evidence.append(
            dict(
                **provenance,
                key=key,
                feature_file=sha(path),
                shape=list(features.shape),
                class_counts=np.bincount(y[idx][y[idx] >= 0]).tolist(),
                feature_seconds=elapsed,
                step_ms=[float(np.diff(t[idx]).min()), float(np.diff(t[idx]).max())]
            )
        )
        datasets.append(pack)
    assert [d["subject"] for d in datasets] == ["乙", "丙", "丁"]
    dump(out / "artifacts/inputs.json", evidence)
    return datasets, sum(d["feature_seconds"] for d in evidence)
