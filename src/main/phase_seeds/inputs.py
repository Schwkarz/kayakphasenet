"""Allow only the checksummed frozen inputs from the matched seed-42 run."""
from protocol import *
from time import perf_counter


def guard(rows, log):
    allowed = {
        (Path(cfg["feature_reference"]) / "artifacts" / (r["slug"] + ".npz")).resolve()
        for r in rows.values()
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
            p.parents[2] == Path.cwd() / "runs"
            and "_phaseseed_" in p.parents[1].name
            and p.parent.name in ("artifacts", "predictions")
        ):
            return
        raise PermissionError(p)

    sys.addaudithook(check)


def prepare(branch, model, rows, out):
    assert model is None
    root = Path(cfg["feature_reference"]) / "artifacts"
    records = read(root / "inputs.json")
    assert [i["subject"] for i in records] == ["乙", "丙", "丁"]
    data = []
    t = perf_counter()
    for i in records:
        person = i["subject"]
        r = rows[person]
        assert (
            i["source"] == r["aligned_npz_sha256"] and i["session"] == r["session_id"]
        )
        assert i["branch"] == branch and i["role"] == (
            "eval" if person == "丁" else "train"
        )
        p = root / (r["slug"] + ".npz")
        assert sha(p) == i["feature_file"]
        with np.load(p) as a:
            d = dict(a)
        assert str(d["key"]) == i["key"] and str(d["subject"]) == person
        assert d["features"].shape == (len(d["y"]), 72 if branch == "L3" else 768, 50)
        assert (
            np.isfinite(d["features"]).all()
            and (np.diff(d["idx"]) == 1).all()
            and (np.diff(d["seg"]) == 0).all()
        )
        assert np.array_equal(d["idx"][:, 0], i["starts"]) and np.allclose(
            np.diff(d["t"]), 10, rtol=0, atol=0.001
        )
        shutil.copyfile(p, out / "artifacts" / p.name)
        data.append(d)
    dump(out / "artifacts/inputs.json", records)
    return data, perf_counter() - t
