import sys, csv, itertools, statistics
from pathlib import Path

sys.path.insert(0, "src/main/other_pretrained_imu")
from protocol import *
from preprocess import *
from encoders import build, encode, digest
from head import FrozenTokenTCN


def synthetic():
    for line in (CONFIG / "upstream.sha256").read_text().splitlines():
        expected, file = line.split()
        assert sha(UP / file) == expected
    sys.path.insert(0, str(UP.resolve()))
    import config, models

    spec = config.PretrainModelConfig(**read(UP / "config/limu_bert.json")["base_v1"])
    m, info = build("L1", cfg)
    rand, rinfo = build("L2", cfg)
    assert digest(rand) == info["initial"]
    ref = models.LIMUBertModel4Pretrain(spec, output_embed=True)
    ref.load_state_dict(
        torch.load(UP / cfg["limu"]["path"], weights_only=True, map_location="cpu"),
        strict=True,
    )
    ref.requires_grad_(False).eval().cuda()
    report = dict(spec=spec._asdict(), weight=info, random=rinfo)
    for n in (120, 80):
        x = torch.randn(2, n, 6, device="cuda")
        trace = []
        a = m(x, trace)
        b = rand(x)
        diff = float((a - ref(x)).abs().max())
        print("reference", n, diff, flush=True)
        assert a.shape == (2, n, 72) and diff < 1e-5 and not torch.equal(a, b)
        reset(777)
        for net, z in [(m, a), (rand, b)]:
            net.train()
            assert (
                not net.training
                and not z.requires_grad
                and torch.equal(z, net(x))
                and not any(v.requires_grad for v in net.parameters())
            )
        report[str(n)] = dict(
            input=list(x.shape),
            embedding_and_blocks=trace,
            reference_max_error=diff,
            repeat_exact=True,
        )
    t = np.arange(400) / 100
    x = np.zeros((2, 400, 6))
    x[0, :, 3] = np.sin(2 * np.pi * 2 * t)
    x[1, :, 3] = np.sin(2 * np.pi * 24 * t)
    x[:, :, 0] = 9.8
    z = downsample(x)
    low = float(np.max(abs(z[0, 10:-10, 3] - x[0, ::5, 3][10:-10])))
    high = float(np.max(abs(z[1, 10:-10, 3])))
    assert low < 0.005 and high < 0.005 and np.allclose(z[:, :, 0], 1)
    x.fill(0)
    x[0, 200, 4] = 1
    f, c, v = encode(None, x, np.tile(t * 1000, (2, 1)))
    assert f[0, 4].argmax() == 40 and c[40] == 2000 and v.all() and not f[1].any()
    assert align(f, c)[0, 4].argmax() == 25
    assert np.array_equal(align(c[None, :], c)[0], np.minimum(GRID, 3950))
    assert np.array_equal(align(GRID, GRID), GRID)
    y = np.zeros(1000, int)
    seg = np.zeros_like(y)
    tt = np.arange(1000) * 10
    for change in ("time", "reverse", "segment"):
        u = tt.copy()
        s = seg.copy()
        if change == "segment":
            s[500:] = 1
        else:
            u[500:] += 100 if change == "time" else -6000
        i = starts(u, s, y, 200)
        assert i.tolist() == [0, 500]
        signal = np.zeros((1000, 6))
        signal[500:] = 123
        assert not downsample(signal[i[:, None] + np.arange(400)])[0].any()
    y[:20] = -100
    assert starts(tt, seg, y, 400).tolist() == [0, 400]
    y[20] = -100
    assert starts(tt, seg, y, 400).tolist() == [400]
    y[:] = 0
    y[10] = -100
    seg[50:] = 1
    idx = tt // 10
    idx[70:] += 100
    assert temporal_scores(y, np.zeros_like(y), tt, idx, seg)["sequences"] == 4
    legacy = old.module("src/main/e2_frozen_slip_tcn/model_v2.py", "legacy")
    reset()
    baseline = legacy.FrozenTokenTCN()
    reset()
    new = FrozenTokenTCN(768)
    assert digest(new) == digest(baseline) and torch.equal(
        new.upsample_matrix, baseline.upsample_matrix
    )
    return dict(
        report,
        low_error=low,
        high_peak=high,
        impulse_center_ms=2000,
        gaps=True,
        head_equal=True,
        grid=GRID.tolist(),
        heads={
            str(d): sum(p.numel() for p in FrozenTokenTCN(d).parameters())
            for d in [6, 72, 768]
        },
    )


def historical():
    folder = Path("paper/results/20260915_four_gold_label_budget_gpu")
    hashes = read("experiments/label_budget/20260915_002_aggregate_audit/sha256.json")
    actual = {k: sha(k) if Path(k).is_file() else None for k in hashes}
    changed = [k for k in actual if actual[k] != hashes[k]]
    print("historical hash differences", changed, flush=True)
    assert not any(
        k.endswith(
            (
                "main_results.csv",
                "per_run_results.csv",
                "protocol.yaml",
                "run_label_budget.py",
            )
        )
        for k in changed
    )
    rows = list(csv.DictReader((folder / "per_run_results.csv").open()))
    assert len(rows) == len(set(r["run_id"] for r in rows)) == 108
    assert {r["protocol_sha256"] for r in rows} == {
        sha("configs/label_budget_20260914/protocol.yaml")
    }
    scores = {
        (
            r["experiment"],
            float(r["fraction"]),
            int(r["seed"]),
            r["test_athlete"],
        ): float(r["macro_f1"])
        for r in rows
    }
    keys = list(itertools.product(range(42, 45), "甲乙丙丁"))
    results = {}
    for row in csv.DictReader((folder / "main_results.csv").open()):
        model, f = row["experiment"], float(row["fraction"])
        means = [
            statistics.mean(scores[model, f, s, a] for a in "甲乙丙丁")
            for s in range(42, 45)
        ]
        mean, sd = statistics.mean(means), statistics.stdev(means)
        assert (
            abs(mean - float(row["subject_equal_macro_f1_mean"])) < 1e-12
            and abs(sd - float(row["subject_equal_macro_f1_seed_sd"])) < 1e-12
        )
        results[model + str(f)] = [mean, sd]
    assert len(results) == 9
    return dict(
        results=results,
        positive=sum(
            scores["E2", 1, s, a] > scores["APRETRAIN", 1, s, a] for s, a in keys
        ),
        hashes=actual,
        changed=changed,
    )


def policy():
    d = Path("data/manifests/unlabeled_20261026_without_mao_qian")
    conf = Path("configs/unlabeled_value_20261026/exclusions.json")
    rule = read(conf)
    a = {**cfg["aliases"], **rule["name_aliases"]}
    canon = lambda p: a.get(p, p)
    excluded = set(rule["excluded_person_ids"])
    pool = read(d / "manifest.json")
    assert pool["policy_sha256"] == sha(conf)
    assert all(
        (canon(r["person_id"]) in excluded) == (r["status"] == "excluded")
        for r in pool["records"]
    )
    dropped = read(d / "excluded_records.json")
    assert {r["sha256"] for r in pool["records"] if r["status"] == "excluded"} == {
        r["sha256"] for r in dropped
    }
    assert sorted((r["relative_path"][:6], r["person_id"]) for r in dropped) == [
        ("202607", "戊"),
        ("202608", "戊"),
        ("202608", "己"),
    ]
    folds = read(d / "fold_pools.json")
    for f in folds:
        held = {f["test_person"], f["validation_person"]}
        for k in ["train_people", "strict_july_people", "expanded_july_people"]:
            assert not (held | excluded) & set(map(canon, f[k]))
    return dict(
        folds=len(folds),
        excluded_records=len(dropped),
        metadata_only=True,
        hashes={str(p): sha(p) for p in [conf, *d.glob("*.json")]},
    )


if __name__ == "__main__":
    env = device()
    synthetic_report = synthetic()
    print("synthetic passed", flush=True)
    result = dict(
        device=env,
        synthetic=synthetic_report,
        history=historical(),
        policy=policy(),
        allowed=list(metadata()),
    )
    assert sha(CACHE / "manifest.json") == cfg["cache_manifest_sha256"]
    cm = read(CACHE / "manifest.json")
    assert (
        cm["checkpoint"]["checkpoint_sha256"] == sha(old.CKPT) == cfg["slip"]["sha256"]
    )
    assert (
        cm["source_manifest_sha256"] == sha(MF)
        and cm["repeatability"]["exact_equal"]
        and cm["inference_attention_dropout"] == 0
    )
    assert (
        sha(cm["attention_source"]) == cm["attention_source_sha256"]
        and sha("src/main/e1_frozen_slip_linear/train_e1.py") == cm["extractor_sha256"]
    )
    snapshot = Path(
        "runs/20260912_001056_v2four_det_e2_testp02_seed42/artifacts/code_snapshot/common_four.py"
    )
    assert sha(snapshot) == cm["code_sha256"]
    assert snapshot.read_text().splitlines() == [
        s for s in Path(old.__file__).read_text().splitlines() if "micro_f1=" not in s
    ]
    result.update(
        builder_snapshot=str(snapshot),
        slip=cm["checkpoint"],
        cache_builder=[cm["code_sha256"], sha(old.__file__)],
        sources=sources(),
        status="passed",
    )
    target = Path(sys.argv[1])
    assert not target.exists()
    dump(target, result)
    print("passed", target)
