"""One seed and one method per process, separate run per held-out subject."""
import sys, datetime, traceback, contextlib, time, shlex, importlib.metadata, fcntl
from pathlib import Path

sys.path[:0] = ["src/main/phase_loso", "scripts/plot"]
from nested import *
from plot_phase_loso import draw


class Pilot(Fold):
    """One fixed development split, never opens or scores an outer holdout."""

    def fit(self, people, validation, epochs, writer):
        c = self.c
        self.current = validation or "refit"
        assert people == [p for p in self.persons if p != validation] and not self.lock
        tr = [self.load(p, "train") for p in people]
        x, y = [
            torch.from_numpy(np.concatenate([d[k] for d in tr])).cuda()
            for k in ["features", "y"]
        ]
        del tr
        valid = y[y >= 0]
        counts = torch.bincount(valid, minlength=4)
        assert (counts > 0).all()
        w = valid.numel() / (4 * counts.float())
        if validation:
            v = self.load(validation, "eval")
            vx = torch.from_numpy(v["features"]).cuda()
        dim = x.shape[1]
        reset(c["seed"])
        head = FrozenTokenTCN(dim).cuda()
        opt = torch.optim.AdamW(
            head.parameters(), lr=c["lr"], weight_decay=c["weight_decay"]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"])
        initial = digest(head)
        if self.init is None:
            self.init = initial
        assert initial == self.init
        ck = (
            self.out
            / "checkpoints"
            / ("inner_" + validation + ".pt" if validation else "last.pt")
        )
        best = -1
        stale = step = be = 0
        orders = []
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            lr = opt.param_groups[0]["lr"]
            order = torch.randperm(len(x), device="cuda")
            orders.append(hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest())
            losses = []
            for ids in order.split(c["batch"]):
                losses.append(update(head, opt, x[ids], y[ids], w)[0])
                step += 1
            sched.step()
            row = dict(
                fit=self.current,
                epoch=epoch,
                global_step=step,
                learning_rate=lr,
                train_loss=float(np.mean(losses)),
                val_loss="",
                accuracy="",
                precision="",
                recall="",
                weighted_f1="",
                macro_f1="",
            )
            if validation:
                probs = predict(head, vx)
                met = old.metrics(v["y"], probs.argmax(-1))
                row["val_loss"] = float(
                    F.nll_loss(
                        torch.from_numpy(probs).transpose(1, 2).clamp_min(1e-30).log(),
                        torch.from_numpy(v["y"]),
                        weight=w.cpu(),
                        ignore_index=-100,
                    )
                )
                for k in ["accuracy", "precision", "recall", "weighted_f1", "macro_f1"]:
                    row[k] = met[k]
                assert np.isfinite(row["val_loss"])
                improve = met["macro_f1"] > best + 1e-6
                if improve:
                    best = met["macro_f1"]
                    be = epoch
                    stale = 0
                    expected = probs
                else:
                    stale += 1
            else:
                improve = epoch == epochs
                met = dict(train_loss=row["train_loss"], selected_epoch=epochs)
            if improve:
                state = dict(
                    model_state_dict=head.state_dict(),
                    optimizer_state_dict=opt.state_dict(),
                    scheduler_state_dict=sched.state_dict(),
                    rng=rng(),
                    epoch=epoch,
                    global_step=step,
                    metric=met,
                    config=c,
                    seed=c["seed"],
                    class_weights=w,
                    train=people,
                    validation=validation,
                    dim=dim,
                    role="inner" if validation else "outer_refit",
                )
                torch.save(state, ck)
            row["seconds"] = time.perf_counter() - start
            if not self.history:
                writer.writerow(row.keys())
            writer.writerow(row.values())
            self.history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if stale >= c["patience"]:
                break
        # The development archive retains both the true last and best validation states.
        torch.save(
            dict(
                model_state_dict=head.state_dict(),
                optimizer_state_dict=opt.state_dict(),
                scheduler_state_dict=sched.state_dict(),
                rng=rng(),
                epoch=epoch,
                global_step=step,
                metric=met,
                config=c,
                seed=c["seed"],
                class_weights=w,
                train=people,
                validation=validation,
                dim=dim,
                role="pilot_last",
            ),
            self.out / "checkpoints/last.pt",
        )
        st = restore(ck, head, opt, sched)
        assert st["seed"] == c["seed"] and st["epoch"] == (be if validation else epochs)
        assert st["scheduler_state_dict"]["last_epoch"] == st["epoch"]
        assert digest(head) != initial
        rec = dict(
            train=people,
            validation=validation,
            epochs=epoch,
            best_epoch=be if validation else None,
            best_macro=best if validation else None,
            weights=w.tolist(),
            initial=initial,
            orders=orders,
            checkpoint=str(ck.relative_to(self.out)),
            sha=sha(ck),
        )
        if validation:
            assert np.array_equal(predict(head, vx), expected)
            self.savepred(
                v, expected, "validation", rec["checkpoint"], "inner_" + validation
            )
            return rec
        return rec, head

    def run(self):
        assert self.c["seed"] == 42 and self.persons == list("乙丙丁")
        torch.cuda.reset_peak_memory_stats()
        self.current = "丁"
        sample = self.load("乙", "train")
        reset(42)
        x = torch.from_numpy(sample["features"][:16]).cuda()
        y = torch.from_numpy(sample["y"][:16]).cuda()
        head = FrozenTokenTCN(x.size(1)).cuda()
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        loss, norm = update(head, opt, x, y, torch.ones(4, device="cuda"))
        before = predict(head, x)
        checkpoint = self.out / "artifacts/smoke.pt"
        torch.save(
            dict(
                model_state_dict=head.state_dict(),
                optimizer_state_dict=opt.state_dict(),
                scheduler_state_dict=sched.state_dict(),
                rng=rng(),
            ),
            checkpoint,
        )
        head = FrozenTokenTCN(x.size(1)).cuda()
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        restore(checkpoint, head, opt, sched)
        assert np.array_equal(before, predict(head, x))
        with (self.out / "metrics.csv").open("x", buffering=1) as f:
            rec = self.fit(["乙", "丙"], "丁", 60, csv.writer(f))
        ck = self.out / rec["checkpoint"]
        shutil.copyfile(ck, self.out / "checkpoints/best_val.pt")
        p = self.out / "predictions/inner_丁.npz"
        self.valid_paths = {p.resolve()}
        with np.load(p) as z:
            yy, pp = z["ground_truth"], z["prediction"]
            met = old.metrics(yy, pp)
            ts = temporal_scores(
                yy,
                pp,
                z["timestamp_ms"],
                z["sample_index"].ravel(),
                z["segment"].ravel(),
            )
        self.valid_paths.clear()
        assert (
            abs(met["macro_f1"] - rec["best_macro"]) < 1e-12
            and ts["valid_samples"] == met["support"]
        )
        assert len(np.unique(pp[yy >= 0])) > 1 and all(
            t["person"] != "甲" for t in self.trace
        )
        dump(
            self.out / "artifacts/opens.json",
            dict(logical=self.trace, opens=self.hooks),
        )
        dump(self.out / "artifacts/inputs.json", self.files)
        dump(
            self.out / "artifacts/audit.json",
            dict(
                status="passed",
                smoke_loss=loss,
                grad_norm=norm,
                inner_replay_exact=True,
                test_calls=0,
            ),
        )
        met.update(
            temporal=ts,
            branch=self.c["branch"],
            run_id=self.out.name,
            seed=42,
            validation="丁",
            train=["乙", "丙"],
            inner=[rec],
            selected_epoch=rec["best_epoch"],
            checkpoint=rec["checkpoint"],
            checkpoint_sha=sha(ck),
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            seconds_per_epoch=statistics.mean(r["seconds"] for r in self.history),
            head_parameters=sum(p.numel() for p in head.parameters()),
        )
        dump(self.out / "metrics.json", met)
        return met


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))


def execute(folder, branch, seed, h, env, pre, plan, source, controller):
    before = time.perf_counter()
    usage = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            env["gpu"],
            "--query-gpu=utilization.gpu,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    assert int(usage.split(",")[-1]) > 3000 and shutil.disk_usage(".").free > 5e9
    pilot = pre["pilot"]
    slug = dict(zip("甲乙丙丁", ["p01", "p02", "p03", "p04"]))[h]
    out = Path("runs") / (
        now().strftime("%Y%m%d_%H%M%S_%f")
        + (
            f"_oxpilot_{branch}_valp04_seed{seed}"
            if pilot
            else f"_oxloso_{branch}_test{slug}_seed{seed}"
        )
    )
    print("start", out, usage, flush=True)
    out.mkdir()
    for sub in ["checkpoints", "artifacts", "predictions", "figures"]:
        (out / sub).mkdir()
    status = "failed"
    commit = "NO_COMMIT"
    note = f"nested LOSO held out {h}, median of three inner best epochs"
    if pilot:
        note = "Chen Hu train, Li validation only, no outer score"
    val = test = ""
    with (out / "train.log").open("x", buffering=1) as log, contextlib.redirect_stdout(
        log
    ), contextlib.redirect_stderr(log):
        try:
            c = dict(
                plan,
                branch=branch,
                seed=seed,
                test=h,
                train=[p for p in plan["subjects"] if p != h],
                feature_archive=str(folder / "features.json"),
                feature_archive_sha=sha(folder / "features.json"),
                head_spec=cfg["head"],
                slip=cfg["slip"],
                limu=yaml.safe_load(
                    Path("configs/limu_shallow/protocol.yaml").read_text()
                )["limu"],
                protocol_sha=pre["plan"],
            )
            if pilot:
                c.update(
                    scope="pilot",
                    validation="丁",
                    test=None,
                    train=["乙", "丙"],
                    subjects=list("乙丙丁"),
                )
            dump(out / "config.yaml", c)
            keys = [
                "CUDA_VISIBLE_DEVICES",
                "TZ",
                "PYTHONHASHSEED",
                "CUBLAS_WORKSPACE_CONFIG",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "PYTHONDONTWRITEBYTECODE",
            ]
            cmd = shlex.join(
                [k + "=" + os.environ[k] for k in keys]
                + [sys.executable, "-u", *sys.argv]
            )
            (out / "command.txt").write_text(cmd + "\n")
            commit = (
                subprocess.run(
                    ["git", "rev-parse", "--verify", "HEAD"],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                or "NO_COMMIT"
            )
            (out / "git_commit.txt").write_text(
                commit
                + "\n"
                + subprocess.check_output(
                    ["git", "status", "--short", "--branch"], text=True
                )
            )
            dump(
                out / "environment.txt",
                dict(
                    env,
                    run_start_gpu=usage,
                    precision=c["precision"],
                    versions={
                        k: importlib.metadata.version(k)
                        for k in [
                            "numpy",
                            "scipy",
                            "scikit-learn",
                            "matplotlib",
                            "pyyaml",
                        ]
                    },
                ),
            )
            for p, d in source.items():
                dst = out / "artifacts/source" / p
                dst.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(p, dst)
                assert sha(dst) == d
            dump(out / "artifacts/source_sha256.json", source)
            cache = {
                k.replace(branch + "s" + str(seed) + "_", branch + "_"): v
                for k, v in pre["files"].items()
                if k.startswith(
                    (branch + ("s" + str(seed) if branch in ["H2", "L4"] else "") + "_")
                )
            }
            assert len(cache) == (3 if pilot else 8)
            fold = (
                Pilot(
                    out,
                    dict(
                        c,
                        subjects=list("乙丙丁"),
                        train=list("乙丙丁"),
                        pilot_fit_people=list("乙丙"),
                    ),
                    cache,
                )
                if pilot
                else Fold(out, c, cache)
            )
            controller[0] = fold
            try:
                m = fold.run()
            finally:
                controller[0] = None
            assert len(list(csv.DictReader((out / "metrics.csv").open()))) == sum(
                q["epochs"] for q in m["inner"]
            ) + (0 if pilot else m["selected_epoch"])
            assert all(
                (out / v).stat().st_size > 0
                for v in [
                    "metrics.json",
                    "predictions/inner_丁.npz" if pilot else "predictions/test.npz",
                    m["checkpoint"],
                    "checkpoints/best_val.pt",
                ]
            )
            draw(out)
            val = statistics.mean(q["best_macro"] for q in m["inner"])
            test = "" if pilot else m["macro_f1"]
            (out / "summary.md").write_text(
                f"""# {out.name}
Development gate only. {c['methods'][branch]}. Validation Macro-F1 {val:.8f}. Chen and Hu trained, Li validated. Seed 42. No outer test. The selected validation checkpoint is checkpoints/best_val.pt. Smoke update, gradient, replay and point recount passed. GPU FP32.
"""
                if pilot
                else f"""# {out.name}

Completed nested cross-athlete comparison. {c['dataset']}, 100% August labels, seed {seed}. {c['methods'][branch]} compared with the registered controls. Frozen features and the shared TCN head. AdamW 0.001, batch 16, cosine 60, patience 10, deterministic GPU FP32.
Train {c['train']}. Three inner validation best epochs {[q['best_epoch'] for q in m['inner']]} with mean selected Macro-F1 {val:.8f}. checkpoints/best_val.pt is the strongest inner checkpoint.
Refit for {m['selected_epoch']} epochs. Only checkpoints/last.pt scored held-out {h}, Macro-F1 {test:.8f}. No training anomaly. See artifacts/refit_lock.json for the pre-test hash.
Report all paired runs with equal athlete weights. This cohort was used for method development. A single fold cannot establish superiority.
"""
            )
            status = "completed"
        except BaseException as e:
            traceback.print_exc()
            note = type(e).__name__ + " " + str(e)[:200]
            (out / "summary.md").write_text(
                "Failed. Retain logs and checkpoints. See metrics.csv for last step. "
                + str(list((out / "checkpoints").iterdir()))
                + "\n"
                + traceback.format_exc()
            )
            raise
        finally:
            with open("experiments/experiment_registry.csv", "a", newline="") as r:
                fcntl.flock(r, fcntl.LOCK_EX)
                csv.writer(r).writerow(
                    [
                        out.name,
                        now().date(),
                        "oxford_pilot" if pilot else "oxford_nested_loso",
                        plan["dataset"],
                        branch,
                        seed,
                        commit,
                        status,
                        val,
                        test,
                        str(
                            out
                            / (
                                "checkpoints/best_val.pt"
                                if pilot
                                else "checkpoints/last.pt"
                            )
                        )
                        if status == "completed"
                        else "",
                        note,
                    ]
                )
                r.flush()
            dump(
                out / "artifacts/runtime.json",
                dict(total_seconds=time.perf_counter() - before),
            )
    dump(
        folder
        / (f"{branch}_{seed}_pilot.json" if pilot else f"{branch}_{seed}_{h}.json"),
        dict(run=str(out)),
    )
    print("completed", out, flush=True)


if __name__ == "__main__":
    folder, branch, seed = sys.argv[1:4]
    seed = int(seed)
    folder = Path(folder)
    planpath = Path("configs/oxford_compare/protocol.yaml")
    plan = yaml.safe_load(planpath.read_text())
    assert (
        branch in plan["methods"]
        and seed in plan["seeds"]
        and str(seed) == os.environ["PYTHONHASHSEED"]
    )
    assert all(
        plan[k] == cfg[k]
        for k in [
            "dataset",
            "manifest_sha256",
            "batch",
            "clip",
            "epochs",
            "patience",
            "lr",
            "weight_decay",
            "augmentation",
        ]
    )
    pre = read(folder / "features.json")
    assert (
        pre["status"] == "passed"
        and pre["plan"] == sha(planpath)
        and pre["manifest"] == sha(MF)
    )
    assert all(sha(p) == d for p, d in pre["sources"].items())
    source = pre["sources"]
    assert source == read(folder / "locked_sources.json")
    env = device()
    controller = [None]

    def guard(event, args):
        if controller[0] is not None:
            controller[0].guard(event, args)

    sys.addaudithook(guard)
    if pre["pilot"]:
        assert seed == 42 and sys.argv[4:] == ["甲"] and branch in ("H0", "H1", "H2")
    for h in sys.argv[4:] or plan["subjects"]:
        assert h in plan["subjects"]
        assert not (folder / f"{branch}_{seed}_{h}.json").exists()
        execute(folder, branch, seed, h, env, pre, plan, source, controller)
