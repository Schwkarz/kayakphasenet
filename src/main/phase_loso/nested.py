"""Nested person-level validation. No outer evaluation access until refit is archived."""
import sys, os, time, csv, statistics, hashlib
from pathlib import Path

sys.path[:0] = ["src/main/slip_depth", "src/main/other_pretrained_imu"]
from protocol import *
from head import FrozenTokenTCN
from run import update, predict, rng, restore
from encoders import digest
from torch.nn import functional as F


class Fold:
    def __init__(self, out, config, cache):
        self.out = out
        self.c = config
        self.cache = cache
        self.lock = None
        self.trace = []
        self.files = {}
        self.persons = config["train"]
        assert self.persons == [p for p in config["subjects"] if p != config["test"]]
        self.valid_paths = set()
        self.current = None
        self.init = None
        self.first = {}
        self.hooks = []
        self.history = []

    def guard(self, event, args):
        if (
            event == "open"
            and isinstance(args[0], str)
            and args[0].endswith((".npy", ".npz", ".jsonl"))
        ):
            p = Path(args[0]).resolve()
            if p not in self.valid_paths:
                raise PermissionError(f"out-of-fold access {p}")
            self.hooks.append(dict(fit=self.current, path=str(p)))

    def load(self, who, role):
        c = self.c
        if self.current == "test":
            assert (
                who == c["test"]
                and role == "eval"
                and self.lock
                and sha(self.out / "checkpoints/last.pt") == self.lock
            )
        elif role == "eval":
            assert self.current == who and who in self.persons
        else:
            assert who in self.persons and who != self.current and role == "train"
        key = f"{c['branch']}_{who}_{role}"
        rec = self.cache[key]
        p = Path(rec["path"])
        self.valid_paths = {p.resolve()}
        try:
            assert sha(p) == rec["sha"]
            with np.load(p) as z:
                d = dict(z)
        finally:
            self.valid_paths.clear()
        assert str(d["subject"]) == who and str(d["key"]) == rec["key"]
        assert (
            rec["metadata"]["role"] == role and rec["metadata"]["branch"] == c["branch"]
        )
        assert str(d["session"]) == rec["metadata"]["session"]
        assert np.isfinite(d["features"]).all()
        assert (np.diff(d["seg"]) == 0).all() and np.allclose(
            np.diff(d["t"]), 10, atol=0.001, rtol=0
        )
        assert np.array_equal(d["idx"][:, 0], rec["metadata"]["starts"])
        self.trace.append(
            dict(fit=self.current, person=who, role=role, key=key, locked_sha=self.lock)
        )
        self.files[key] = rec
        return d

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

    def savepred(self, d, probs, split, checkpoint, stem):
        assert np.isfinite(probs).all() and np.allclose(probs.sum(-1), 1)
        out = self.out / "predictions" / (stem + ".npz")
        self.valid_paths = {out.resolve()}
        np.savez(
            out,
            subject_id=d["subject"],
            session_id=d["session"],
            sample_index=d["idx"],
            timestamp_ms=d["t"],
            segment=d["seg"],
            valid=d["y"] >= 0,
            ground_truth=d["y"],
            prediction=probs.argmax(-1),
            probability=probs,
            split=split,
            checkpoint=checkpoint,
            run_id=self.out.name,
        )
        self.valid_paths.clear()

    def run(self):
        c = self.c
        torch.cuda.reset_peak_memory_stats()
        with (self.out / "metrics.csv").open("x", buffering=1) as f:
            log = csv.writer(f)
            inner = [
                self.fit([p for p in self.persons if p != v], v, c["epochs"], log)
                for v in self.persons
            ]
            selected = statistics.median(r["best_epoch"] for r in inner)
            best = max(inner, key=lambda r: r["best_macro"])
            shutil.copyfile(
                self.out / best["checkpoint"], self.out / "checkpoints/best_val.pt"
            )
            dump(
                self.out / "artifacts/selection.json",
                dict(inner=inner, epoch=selected, best_inner=best["validation"]),
            )
            final, head = self.fit(self.persons, None, selected, log)
        self.lock = final["sha"]
        dump(self.out / "artifacts/refit_lock.json", final)
        self.current = "test"
        d = self.load(c["test"], "eval")
        assert (
            len(self.trace) == 13
            and sum(i["person"] == c["test"] for i in self.trace) == 1
        )
        probs = predict(head, torch.from_numpy(d["features"]).cuda())
        self.savepred(d, probs, "test", final["checkpoint"], "test")
        pred = probs.argmax(-1)
        y = d["y"]
        met = old.metrics(y, pred)
        ts = temporal_scores(y, pred, d["t"], d["idx"].ravel(), d["seg"].ravel())
        assert ts["valid_samples"] == met["support"]
        valid = y >= 0
        mat = np.bincount(
            (4 * y[valid] + pred[valid]).astype(int), minlength=16
        ).reshape(4, 4)
        assert mat.tolist() == met["confusion_matrix"]
        assert (
            abs(
                np.mean(2 * mat.diagonal() / np.maximum(1, mat.sum(0) + mat.sum(1)))
                - met["macro_f1"]
            )
            < 1e-12
        )
        assert sha(self.out / "checkpoints/last.pt") == self.lock
        dump(self.out / "artifacts/inputs.json", self.files)
        dump(
            self.out / "artifacts/opens.json",
            dict(logical=self.trace, opens=self.hooks),
        )
        dump(
            self.out / "artifacts/audit.json",
            dict(
                status="passed",
                inner_replay_exact=True,
                test_after_lock=True,
                test_calls=1,
                selection=selected,
                test_sha=self.lock,
            ),
        )
        met.update(
            temporal=ts,
            run_id=self.out.name,
            branch=c["branch"],
            test=c["test"],
            seed=c["seed"],
            train=self.persons,
            inner=inner,
            selected_epoch=selected,
            initial=self.init,
            orders=final["orders"],
            weights=final["weights"],
            checkpoint=final["checkpoint"],
            checkpoint_sha=self.lock,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            head_parameters=sum(p.numel() for p in head.parameters()),
        )
        dump(self.out / "metrics.json", met)
        return met
