"""Verified per-layer cached features only. The upstream sensor encoder is never trained."""
from protocol import *
from time import perf_counter


def guard(rows, log):
    root = Path(sys.argv[1]).resolve().parent / "features"
    assert set(rows) == set(cfg["allowed"])
    allowed = {
        root / s / (slug + ".npz")
        for s in sys.argv[2:]
        for slug in cfg["allowed"].values()
    }

    def check(event, args):
        if (
            event != "open"
            or not isinstance(args[0], str)
            or not args[0].endswith((".npz", ".npy", ".jsonl"))
        ):
            return
        p = Path(args[0]).resolve()
        if p in allowed:
            log.append(str(p))
            return
        if (
            p.parents[2] == (Path.cwd() / "runs")
            and "_slipdepth_" in p.parents[1].name
            and p.parent.name in ("artifacts", "predictions")
        ):
            return
        raise PermissionError(p)

    sys.addaudithook(check)


def prepare(branch, model, rows, out):
    assert model is None
    report = read(out / "artifacts/preflight.json")
    records = report["features"][branch]
    data = []
    seconds = 0.0
    for (person, r), info in zip(rows.items(), records):
        assert (
            info["subject"] == person
            and info["branch"] == branch
            and info["source"] == r["aligned_npz_sha256"]
        )
        assert info["role"] == ("eval" if person == "丁" else "train")
        file = Path(report["cache"]) / branch / (r["slug"] + ".npz")
        assert sha(file) == info["feature_file"]
        t = perf_counter()
        with np.load(file) as z:
            d = {k: z[k] for k in z.files}
        seconds += perf_counter() - t
        assert str(d["key"]) == info["key"] and str(d["session"]) == r["session_id"]
        assert (
            d["features"].shape == (len(d["idx"]), 768, 50)
            and np.isfinite(d["features"]).all()
        )
        assert np.array_equal(d["idx"][:, 0], info["starts"])
        assert (np.diff(d["idx"]) == 1).all() and (np.diff(d["seg"]) == 0).all()
        assert np.allclose(np.diff(d["t"]), 10, atol=0.001, rtol=0)
        assert ((d["y"] >= 0).sum(1) >= 380).all()
        data.append(d)
        shutil.copyfile(file, out / "artifacts" / file.name)
    assert [str(d["subject"]) for d in data] == ["乙", "丙", "丁"]
    dump(out / "artifacts/inputs.json", records)
    return data, seconds
