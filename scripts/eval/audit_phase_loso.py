"""Read-only archive and isolation checks. No outer model is applied a second time."""
import csv, sys, json, hashlib, statistics, itertools
from pathlib import Path
import numpy as np
import torch
import time
from collections import Counter


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def check(batch, dev, target):
    torch.set_num_threads(1)
    cache = read(batch / "features.json")
    lock = read(batch / "locked_sources.json")
    assert all(sha(p) == v for p, v in lock.items())
    cfiles = cache["files"]
    assert cache["status"] == "passed" and len(cfiles) == 32
    counts = {}
    for k, d in cfiles.items():
        assert sha(d["path"]) == d["sha"]
        with np.load(d["path"]) as z:
            assert str(z["key"]) == d["key"]
            y = z["y"]
            counts[k] = np.bincount(y[y >= 0], minlength=4)
    refs = {
        (r["model"], int(r["seed"])): Path("runs") / r["run"]
        for r in csv.DictReader((dev / "per_run_results.csv").open())
    }
    assert len(refs) == 12
    reports = {}
    shared = {}
    matches = []
    pending = list(itertools.product(refs, "甲乙丙丁"))
    deadline = time.monotonic() + 3600
    while pending:
        ready = [
            k for k in pending if (batch / f"{k[0][0]}_{k[0][1]}_{k[1]}.json").is_file()
        ]
        if not ready:
            if "--follow" not in sys.argv or time.monotonic() > deadline:
                raise RuntimeError(pending)
            time.sleep(15)
            continue
        (b, s), h = ready[0]
        pending.remove(ready[0])
        p = Path(read(batch / f"{b}_{s}_{h}.json")["run"])
        m = read(p / "metrics.json")
        conf = read(p / "config.yaml")
        assert (conf["branch"], conf["seed"], conf["test"]) == (b, s, h)
        assert conf["protocol_sha"] == cache["plan"] and conf[
            "feature_archive_sha"
        ] == sha(batch / "features.json")
        assert read(p / "artifacts/source_sha256.json") == lock
        assert all(sha(p / "artifacts/source" / k) == v for k, v in lock.items())
        assert not (p / "predictions/validation.npz").exists()
        trace = read(p / "artifacts/opens.json")
        inputs = read(p / "artifacts/inputs.json")
        used = trace["logical"]
        expected = []
        for v in conf["train"]:
            expected.extend((v, u, "train") for u in conf["train"] if u != v)
            expected.append((v, v, "eval"))
        expected.extend(("refit", u, "train") for u in conf["train"])
        expected.append(("test", h, "eval"))
        assert [(i["fit"], i["person"], i["role"]) for i in used] == expected
        assert (
            all(i["locked_sha"] is None for i in used[:-1])
            and used[-1]["locked_sha"] == m["checkpoint_sha"]
        )
        assert all(
            i["key"] == f"{b}_{i['person']}_{i['role']}"
            and inputs[i["key"]] == cfiles[i["key"]]
            for i in used
        )
        allowed = {
            (i["fit"], str(Path(cfiles[i["key"]]["path"]).resolve())) for i in used
        }
        writes = {
            (i, str((p / "predictions" / ("inner_" + i + ".npz")).resolve()))
            for i in conf["train"]
        }
        writes.add(("test", str((p / "predictions/test.npz").resolve())))
        opened = {(i["fit"], i["path"]) for i in trace["opens"]}
        assert opened == allowed | writes, (
            p,
            opened - (allowed | writes),
            (allowed | writes) - opened,
        )
        assert read(p / "artifacts/audit.json")["test_calls"] == 1
        sel = read(p / "artifacts/selection.json")
        final = read(p / "artifacts/refit_lock.json")
        assert sel["inner"] == m["inner"] and final["sha"] == m["checkpoint_sha"]
        assert (
            sha(p / "checkpoints/best_val.pt")
            == max(m["inner"], key=lambda f: f["best_macro"])["sha"]
        )
        history = list(csv.DictReader((p / "metrics.csv").open()))
        equal = None
        for fit in m["inner"] + [final]:
            v = fit["validation"]
            rows = [r for r in history if r["fit"] == (v or "refit")]
            assert fit["epochs"] == len(rows) == len(fit["orders"])
            assert fit["train"] == [u for u in conf["train"] if u != v]
            assert fit["initial"] == m["initial"]
            ns = sum(counts[f"{b}_{u}_train"] for u in fit["train"])
            assert np.allclose(
                np.array(fit["weights"]), ns.sum() / (4 * ns), atol=1e-6, rtol=1e-6
            )
            key = (s, h, v)
            prior = shared.setdefault(key, fit["orders"])
            assert prior[: len(fit["orders"])] == fit["orders"][: len(prior)]
            if len(prior) < len(fit["orders"]):
                shared[key] = fit["orders"]
            assert sha(p / fit["checkpoint"]) == fit["sha"]
            st = torch.load(
                p / fit["checkpoint"], map_location="cpu", weights_only=True
            )
            assert (
                st["config"] == conf
                and st["seed"] == s
                and st["train"] == fit["train"]
                and st["validation"] == v
            )
            assert st["epoch"] == st["scheduler_state_dict"]["last_epoch"] and st[
                "global_step"
            ] == int(rows[st["epoch"] - 1]["global_step"])
            assert set(["optimizer_state_dict", "rng", "model_state_dict"]) <= set(st)
            if v:
                best = -1
                for j, row in enumerate(rows, 1):
                    assert int(row["epoch"]) == j
                    if float(row["macro_f1"]) > best + 1e-6:
                        best = float(row["macro_f1"])
                        be = j
                assert (
                    best == fit["best_macro"] and be == st["epoch"] == fit["best_epoch"]
                )
                assert len(rows) == min(be + 10, 60)
                path = p / "predictions" / ("inner_" + v + ".npz")
                if v == "丁" and h == "甲":
                    ref = refs[b, s]
                    with np.load(path) as a, np.load(
                        ref / "predictions/validation.npz"
                    ) as z:
                        equal = np.array_equal(a["probability"], z["probability"])
                        matches.append(
                            dict(
                                model=b,
                                seed=s,
                                exact=bool(equal),
                                max_error=float(
                                    np.max(np.abs(a["probability"] - z["probability"]))
                                ),
                                best_epoch_equal=be
                                == read(ref / "metrics.json")["best_epoch"],
                            )
                        )
            else:
                assert all(not r["macro_f1"] and not r["val_loss"] for r in rows)
                assert (
                    st["epoch"]
                    == statistics.median(q["best_epoch"] for q in m["inner"])
                    == m["selected_epoch"]
                    == sel["epoch"]
                    == len(rows)
                )
                path = p / "predictions/test.npz"
            with np.load(path) as z, np.load(
                cfiles[f"{b}_{v or h}_eval"]["path"]
            ) as src:
                assert (
                    str(z["checkpoint"]) == fit["checkpoint"]
                    and str(z["subject_id"]) == (v or h)
                    and str(z["session_id"]) == str(src["session"])
                )
                for k, a in [
                    ("ground_truth", "y"),
                    ("sample_index", "idx"),
                    ("timestamp_ms", "t"),
                    ("segment", "seg"),
                ]:
                    assert np.array_equal(z[k], src[a])
                assert np.array_equal(
                    z["valid"], z["ground_truth"] >= 0
                ) and np.array_equal(z["prediction"], z["probability"].argmax(-1))
                good = z["valid"]
                y = z["ground_truth"][good]
                pred = z["prediction"][good]
                cm = np.bincount(4 * y + pred, minlength=16).reshape(4, 4)
                macro = np.mean(2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1)))
                assert abs(macro - (fit["best_macro"] if v else m["macro_f1"])) < 1e-12
            del st
        reports[p.name] = dict(
            inner=[q["best_epoch"] for q in m["inner"]],
            refit=m["selected_epoch"],
            verified_reads=len(used),
            actual_open_events=len(trace["opens"]),
            refit_sha=final["sha"],
        )
        print("verified", p.name, flush=True)
    assert len(reports) == 48 and len(matches) == 12
    with target.open("x") as f:
        json.dump(
            dict(
                status="passed",
                runs=reports,
                dev_reproduction=matches,
                source=sha(__file__),
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:4]))
