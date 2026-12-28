"""Audit saved stage-058 artifacts on CPU; no training or model inference.

The only output mutation is <experiment>/audit.json.  Final best_val.pt is a
seed-42 source-validation checkpoint, including for seed-43/44 final refits;
last.pt is the final model evaluated on Liu.  Source-only last.pt is explicitly
allowed to be the final source fold's inner-validation checkpoint.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import yaml

NAMES = ["entry_catch", "pull_drive", "exit_release", "recovery"]
SLUG = {"乙": "p02", "丙": "p03", "丁": "p04"}
HASH_CACHE = {}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in HASH_CACHE:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        HASH_CACHE[key] = h.hexdigest()
    return HASH_CACHE[key]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def close(a, b, location="value"):
    if isinstance(a, dict):
        check(isinstance(b, dict) and a.keys() == b.keys(), location + " keys")
        for key in a:
            close(a[key], b[key], location + "/" + str(key))
    elif isinstance(a, (list, tuple)):
        check(len(a) == len(b), location + " length")
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, location + "/" + str(i))
    elif isinstance(a, (int, float, np.number)) and not isinstance(a, bool):
        check(b is not None and np.isfinite(a) and np.isfinite(b)
              and abs(float(a) - float(b)) < 1e-10, location + " differs")
    else:
        check(a == b, location + " differs")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def points(labels, predictions):
    y, p = labels.reshape(-1), predictions.reshape(-1)
    mask = y >= 0
    y, p = y[mask], p[mask]
    check(len(y) > 0 and np.isin(y, range(4)).all()
          and np.isin(p, range(4)).all(), "point label range")
    cm = np.bincount(4 * y + p, minlength=16).reshape(4, 4)
    support, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) > 0)
    accuracy = float(tp.sum() / support.sum())
    return dict(accuracy=accuracy, balanced_accuracy=float(recall[support > 0].mean()),
                macro_f1=float(f1.mean()), micro_f1=accuracy,
                weighted_f1=float((f1 * support).sum() / support.sum()),
                precision=float(precision.mean()), recall=float(recall.mean()),
                f1=float(f1.mean()), support=int(support.sum()), confusion_matrix=cm.tolist(),
                per_class={n: dict(precision=float(precision[i]), recall=float(recall[i]),
                                   f1=float(f1[i]), support=int(support[i]))
                           for i, n in enumerate(NAMES)})


def tensor_states_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class Audit:
    def __init__(self, root, exp):
        self.root, self.exp = root, exp
        self.protocol_file = root / "configs/kayakphase_full_improve_20261030/protocol.yaml"
        self.p = read(self.protocol_file)
        self.prefix = self.p["run_prefix"]
        self.common = module(root / "src/main/common_four_deterministic/common_four.py", "audit_full_common")
        self.temporal = module(root / "scripts/eval/temporal_segmentation_metrics_20260913.py", "audit_full_temporal")
        self.c = module(root / "src/main/kayakphase_full_improve_20261030/components.py", "audit_full_components")
        self.sources_verified = 0
        self.stage = "initialization"
        self.run_results = {}

    def run_dir(self, name):
        return self.root / "runs" / name

    def completeness(self, out, candidate, seed, role):
        for name in ["config.yaml", "command.txt", "git_commit.txt", "environment.txt",
                     "metrics.json", "metrics.csv", "train.log", "summary.md",
                     "checkpoints/last.pt", "checkpoints/best_val.pt", "artifacts/source_hashes.json"]:
            check((out / name).is_file() and (out / name).stat().st_size > 0,
                  str(out / name) + " missing or empty")
        for name in ["checkpoints", "figures", "predictions", "artifacts"]:
            check((out / name).is_dir(), str(out / name) + " directory missing")
        config = yaml.safe_load((out / "config.yaml").read_text())
        close(config, dict(self.p, candidate=candidate, seed=seed, run_role=role), str(out) + "/config")
        environment = read(out / "environment.txt")
        check(environment["cuda_available"] and environment["precision"] == "float32"
              and environment["deterministic_algorithms"] and not environment["amp_enabled"]
              and not environment["tf32_matmul"] and not environment["tf32_cudnn"], "GPU precision/determinism record")
        check(environment["cublas_workspace_config"] == ":4096:8"
              and "4080" in environment["device_name"], "recorded CUDA environment")
        sources = read(out / "artifacts/source_hashes.json")
        for source, rec in sources.items():
            check(sha(source) == rec["sha256"] == sha(rec["snapshot"]), "source/snapshot hash: " + source)
            self.sources_verified += 1

    def data_checks(self):
        self.stage = "data/cache provenance"
        p = self.p
        check(p["source_people"] == ["乙", "丙", "丁"] and p["outer_test"] == "甲", "source/test people")
        check(p["unlabeled_people"] == ["庚", "辛"] and p["excluded_people"] == ["戊", "己"], "U/exclusions")
        check(not p["july_used"] and p["label_fraction"] == p["inner_validation_label_fraction"] == 1., "label budget")
        check(sha(self.common.MANIFEST) == p["manifest_sha256"], "gold manifest hash")
        self.manifest = self.common.manifest()
        self.people = {r["athlete_id"]: r for r in self.manifest["sessions"]}
        self.data = {role: {person: self.common.data_for(self.people[person], role, False)
                           for person in p["source_people"] + ["甲"]}
                     for role in ["train", "eval"]}
        cache = read(self.common.CACHE / "manifest.json")
        check(cache["source_manifest_sha256"] == p["manifest_sha256"], "feature provenance")
        check(cache["repeatability"]["exact_equal"] and cache["inference_attention_dropout"] == 0., "frozen encoder cache determinism")
        for person in p["source_people"] + ["甲"]:
            for role in ["train", "eval"]:
                item = cache["files"][self.people[person]["slug"] + "_" + role]
                check(sha(item["path"]) == item["sha256"], "labeled feature cache hash")
                with np.load(item["path"]) as z:
                    for key in ["y", "t", "start"]:
                        check(np.array_equal(z[key], self.data[role][person][key]), "feature/raw support: " + person + role + key)
                    check(z["x"].shape == (len(z["y"]), 768, 50), "SLIP feature shape")
        check(sha(p["encoder_checkpoint"]) == p["encoder_checkpoint_sha256"], "encoder hash")
        extra_path = self.root / p["extra_manifest"]
        check(sha(extra_path) == p["extra_manifest_sha256"], "extra manifest hash")
        extra = read(extra_path)
        check(extra["people"] == p["unlabeled_people"] and extra["no_phase_labels"]
              and not extra["july_used"] and extra["outer_test_excluded"] == "甲"
              and extra["excluded_people"] == p["excluded_people"], "unlabeled person isolation")
        for r in list(extra["source_references"].values()) + [extra["builder"]]:
            check(sha(r["path"]) == r["sha256"], "extra source reference")
        raw_parts, owners = [], []
        for i, person in enumerate(p["unlabeled_people"]):
            r = next(r for r in extra["records"] if r["person"] == person)
            check(r["relative_path"].startswith("20260813/") and not r["phase_labels_read"]
                  and not r["phase_labels_present"] and not r["selection_uses_model_confidence"], "August-only unlabeled contract")
            check(sha(r["raw_path"]) == r["raw_sha256"] and sha(r["cache"]) == r["cache_sha256"], "U raw/cache hashes")
            with np.load(r["cache"]) as z:
                check(set(z.files) == {"x", "t", "start", "sample_ids"}, "no U labels")
                check(len(z["x"]) == r["train_windows"], "U window count")
                raw_parts.append(z["x"].copy())
                owners.extend([i] * len(z["x"]))
        raw = np.concatenate(raw_parts)
        raw = (raw / (np.abs(raw).mean(-1, keepdims=True) + 1e-6)).astype("float32")
        self.ucache = self.root / "data/derived/kayakphase_full_improve_20261030"
        meta = read(self.ucache / "manifest.json")
        check(meta["people"] == p["unlabeled_people"] and meta["no_phase_labels"]
              and meta["frozen_encoder_unchanged"] and meta["exact_repeatability"], "U feature manifest")
        check(meta["extra_manifest_sha256"] == p["extra_manifest_sha256"]
              and meta["file_sha256"] == sha(self.ucache / "views.npz"), "U views hash")
        pre = read(self.run_dir(self.prefix + "_preflight_seed42") / "metrics.json")
        close(pre["u_cache"], meta, "preflight cached views")
        with np.load(self.ucache / "views.npz") as z:
            check(set(z.files) == {"weak", "raw", "strong", "strong_raw", "owner"}, "view bank has no labels")
            check(np.array_equal(z["raw"], raw) and np.array_equal(z["owner"], owners), "U window ownership/raw exact")
            check(z["weak"].shape == (186, 768, 50) and z["strong"].shape == (4, 186, 768, 50), "U feature dimensions")
            gen = np.random.default_rng(p["view_bank_seed"])
            for v in range(p["strong_view_bank"]):
                check(np.array_equal(z["strong_raw"][v], self.c.strong_view(raw, gen)), "strong amplitude view reproducibility")
            for key in z.files:
                check(np.isfinite(z[key]).all(), "nonfinite view bank: " + key)
        self.u_checks = dict(people=p["unlabeled_people"], windows=len(raw),
                             owner_counts=np.bincount(owners).tolist(), no_phase_labels=True,
                             raw_and_strong_views_exact=True, cache_hash_verified=True, july_used=False)

    def checkpoint(self, path, candidate, seed, train, val, epoch, steps):
        z = load_checkpoint(path)
        for key in ["model_state_dict", "student_state_dict", "teacher_state_dict", "optimizer_state_dict",
                    "scheduler_state_dict", "rng_state", "u_rng_state", "class_counts", "class_weights"]:
            check(key in z, str(path) + " missing " + key)
        close(z["config"], self.p, "checkpoint protocol")
        close(z["candidate"], candidate, "checkpoint candidate")
        check(z["seed"] == seed and z["epoch"] == epoch and z["global_step"] == steps, "checkpoint epoch/seed/steps")
        check(z["train_people"] == train and z["validation_person"] == val, "checkpoint split")
        check("甲" not in train and val not in train and val != "甲", "checkpoint person isolation")
        check(z["checkpoint_role"] == ("inner_validation" if val else "outer_refit"), "checkpoint role")
        check(z["unlabeled_people"] == (self.p["unlabeled_people"] if candidate["ssl"] else [])
              and not z["july_used"], "checkpoint unlabeled split")
        check(z["encoder_checkpoint_sha256"] == self.p["encoder_checkpoint_sha256"], "checkpoint encoder")
        check(z["evaluation_weights"] == ("EMA" if candidate["ema"] else "student"), "evaluation weights kind")
        check(tensor_states_equal(z["model_state_dict"], z["teacher_state_dict"] if candidate["ema"] else z["student_state_dict"]), "saved evaluation weights")
        check((z["teacher_state_dict"] is not None) == candidate["ema"], "teacher presence")
        y = np.concatenate([self.data["train"][person]["y"] for person in train])
        counts = np.bincount(y[y >= 0], minlength=4)
        check(np.array_equal(z["class_counts"].numpy(), counts), "training-only class counts")
        expected = torch.tensor(int(counts.sum())) / (4 * torch.tensor(counts).float())
        # GPU FP32 division may differ from the CPU recomputation by one ULP.
        check(torch.allclose(z["class_weights"], expected, rtol=2e-7, atol=1e-7), "class weights")
        check(z["scheduler_state_dict"]["last_epoch"] == epoch, "scheduler epoch")
        check(z["optimizer_state_dict"]["state"], "optimizer state missing")
        for state in z["optimizer_state_dict"]["state"].values():
            check(int(state["step"]) == steps, "optimizer update count")
        check(set(z["rng_state"]) == {"python", "numpy", "torch", "cuda"}, "RNG completeness")
        return z

    def curves(self, fit, candidate, seed):
        rows = fit["curves"]
        check(len(rows) == fit["epochs_ran"], "curve epoch count")
        train = fit["train_people"]
        windows = sum(len(self.data["train"][person]["x"]) for person in train)
        spe = math.ceil(windows / self.p["batch_size"])
        check(fit["labeled_windows"] == windows and fit["steps_per_epoch"] == spe
              and fit["steps"] == spe * len(rows), "fit label/update budget")
        for epoch, row in enumerate(rows, 1):
            check(row["epoch"] == epoch and row["global_step"] == epoch * spe
                  and row["labeled_windows"] == windows and row["seed"] == seed
                  and row["candidate"] == candidate["name"], "curve identity")
            weights = [self.p["unsupervised_weight"] * min(1., max(0.,
                       (step - self.p["warmup_epochs"] * spe + 1) / (self.p["ramp_epochs"] * spe)))
                       if candidate["ssl"] else 0. for step in range((epoch - 1) * spe, epoch * spe)]
            close(row["u_weight"], np.mean(weights), "consistency ramp")
            active = sum(w > 0 for w in weights)
            check(row["u_points"] == active * self.p["unlabeled_batch_size"] * 400, "U point budget")
            check(row["draws_wang"] + row["draws_xu"] == active * self.p["unlabeled_batch_size"], "U draws")
            check(sum(row["pseudo_" + str(i)] for i in range(4)) == row["u_accepted"], "pseudo class counts")
            check(0 <= row["u_accepted"] <= row["u_points"], "U accepted range")
            close(row["u_acceptance"], row["u_accepted"] / row["u_points"] if row["u_points"] else 0., "U acceptance")
            if not active:
                check(row["unsupervised_loss"] == 0., "warmup/supervised U loss")
            else:
                check(row["draws_wang"] > 0 and row["draws_xu"] > 0, "both U people sampled")
            if fit["validation_person"]:
                check(np.isfinite(row["val_macro_f1"]) and np.isfinite(row["val_loss"]), "real source validation")
            else:
                check(row["val_macro_f1"] is None and row["val_loss"] is None, "no outer refit validation")
        return dict(points=sum(r["u_points"] for r in rows), accepted=sum(r["u_accepted"] for r in rows),
                    draws_wang=sum(r["draws_wang"] for r in rows), draws_xu=sum(r["draws_xu"] for r in rows))

    def source_checks(self):
        self.stage = "source selection"
        source = []
        self.inner = {}
        for candidate in self.p["candidates"]:
            name = candidate["name"]
            out = self.run_dir(self.prefix + "_source_" + name + "_seed42")
            self.completeness(out, candidate, 42, "source_selection")
            metrics = read(out / "metrics.json")
            check(metrics["status"] == "completed_source_only" and not metrics["outer_test_evaluated"], "source-only result")
            check(not (out / "predictions/test_predictions.npz").exists(), "source-only run has outer predictions")
            fits = read(out / "artifacts/inner_results.json")
            close(fits, metrics["inner"], "source fit records")
            check([r["validation_person"] for r in fits] == self.p["source_people"], "source fold order")
            self.inner[name] = fits
            for fit in fits:
                val = fit["validation_person"]
                train = [person for person in self.p["source_people"] if person != val]
                check(fit["train_people"] == train and fit["seed"] == 42, "inner train people")
                u_stats = self.curves(fit, candidate, 42)
                best, best_epoch, stale = -1., 0, 0
                for row in fit["curves"]:
                    if row["val_macro_f1"] > best + 1e-6:
                        best, best_epoch, stale = row["val_macro_f1"], row["epoch"], 0
                    else:
                        stale += 1
                    check(stale < self.p["source_patience"] or row["epoch"] == fit["epochs_ran"], "early stopping boundary")
                check(stale >= self.p["source_patience"] or fit["epochs_ran"] == self.p["max_source_epochs"], "source stopping rule")
                close(best, fit["best_macro_f1"], "source best score")
                check(best_epoch == fit["best_epoch"], "source best epoch")
                for kind, epoch in [("best", best_epoch), ("last", fit["epochs_ran"])]:
                    ckpt = self.checkpoint(out / "checkpoints" / ("inner_" + SLUG[val] + "_" + kind + ".pt"),
                                           candidate, 42, train, val, epoch, epoch * fit["steps_per_epoch"])
                    close(ckpt["metric"]["macro_f1"], fit["curves"][epoch - 1]["val_macro_f1"], "checkpoint validation score")
                    del ckpt
                with np.load(out / "predictions" / ("inner_" + SLUG[val] + "_best.npz")) as z:
                    for saved, original in [("labels", "y"), ("timestamp_ms", "t"), ("start", "start")]:
                        check(np.array_equal(z[saved], self.data["eval"][val][original]), "inner prediction support")
                    check(np.array_equal(z["predictions"], z["probabilities"].argmax(-1)), "inner argmax")
                    check(np.isfinite(z["probabilities"]).all()
                          and np.allclose(z["probabilities"].sum(-1), 1., atol=2e-6), "inner probabilities")
                    close(points(z["labels"], z["predictions"])["macro_f1"], best, "source best prediction metric")
            check(sha(out / "checkpoints/last.pt") == sha(fits[-1]["last_checkpoint"]), "source-only last.pt role")
            best_fit = max(fits, key=lambda x: x["best_macro_f1"])
            check(sha(out / "checkpoints/best_val.pt") == sha(best_fit["best_checkpoint"]), "source best_val role")
            r = dict(candidate=name, score=float(np.mean([x["best_macro_f1"] for x in fits])),
                     refit_epochs=max(1, int(math.floor(np.median([x["best_epoch"] for x in fits]) + .5))),
                     per_person={x["validation_person"]: x["best_macro_f1"] for x in fits},
                     inner_best_epochs=[x["best_epoch"] for x in fits], run_id=out.name)
            for key, value in r.items():
                close(value, metrics[key], "source aggregate/" + key)
            source.append(r)
            self.check_csv_curves(out, [row for fit in fits for row in fit["curves"]])
            self.run_results[out.name] = dict(role="source_selection", folds=3,
                                              no_outer_predictions=True, source_metrics_recomputed=True)
        close(source, read(self.exp / "source_candidates.json"), "source candidates file")
        with (self.exp / "source_candidates.csv").open(encoding="utf-8-sig") as f:
            csv_source = list(csv.DictReader(f))
        check(len(csv_source) == len(source), "source CSV count")
        for saved, expected in zip(csv_source, source):
            for key in ["candidate", "run_id"]:
                check(saved[key] == expected[key], "source CSV identity")
            for key in ["score", "refit_epochs"]:
                close(float(saved[key]), expected[key], "source CSV number")
        close(source, self.selection["source_candidates"], "frozen source candidates")
        winner = max(source[1:], key=lambda r: r["score"])
        close(winner, self.selection["winner"], "winner ranking")
        close(source[0], self.selection["original"], "original selection")
        # Identical labeled warmup for each supervised/SSL counterpart.
        for a, b in [("ema", "mean_teacher"), ("detail_ema", "detail_teacher")]:
            for left, right in zip(self.inner[a], self.inner[b]):
                for i in range(min(self.p["warmup_epochs"], len(left["curves"]), len(right["curves"]))):
                    for key in ["warmup_student_sha256", "warmup_teacher_sha256"]:
                        check(left["curves"][i][key] == right["curves"][i][key], "source matched warmup weights")
        self.source = source

    def check_csv_curves(self, out, expected):
        with (out / "metrics.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        check(len(rows) == len(expected), "metrics.csv row count")
        check(sha(out / "metrics.csv") == sha(out / "figures/data/training_curve.csv"), "curve CSV copy")
        for actual, exp in zip(rows, expected):
            for key, value in exp.items():
                if value is None:
                    check(actual[key] == "", "blank validation CSV")
                elif isinstance(value, (int, float, np.number)):
                    close(float(actual[key]), value, "CSV/" + key)
                else:
                    check(actual[key] == str(value), "CSV string/" + key)

    def freeze_checks(self):
        self.stage = "freeze chronology"
        self.summary = read(self.exp / "summary.json")
        check(self.summary["status"] == "completed", "experiment not complete")
        close(self.summary["protocol"], self.p, "summary protocol")
        self.selection = read(self.exp / "selection_frozen_before_test.json")
        self.frozen = read(self.exp / "all_final_models_frozen.json")
        self.access = read(self.exp / "outer_access.json")
        parse = dt.datetime.fromisoformat
        check(parse(self.selection["frozen_at"]) <= parse(self.frozen["frozen_at"])
              <= parse(self.access["accessed_at"]) <= parse(self.summary["completed_at"]), "freeze/access chronology")
        check(self.selection["source_only_selection"] and not self.selection["current_outer_labels_parsed"]
              and not self.frozen["outer_labels_parsed"] and self.selection["prior_test_seen"], "selection declaration")
        check(self.selection["protocol_sha256"] == sha(self.protocol_file), "frozen protocol hash")
        check(self.frozen["selection_sha256"] == sha(self.exp / "selection_frozen_before_test.json"), "selection freeze hash")
        check(self.access["freeze_sha256"] == sha(self.exp / "all_final_models_frozen.json"), "outer access freeze hash")
        check(self.access["people"] == ["甲"], "outer access person")
        check(self.selection["unlabeled_cache_manifest_sha256"] == sha(self.ucache / "manifest.json")
              and self.selection["unlabeled_cache_file_sha256"] == sha(self.ucache / "views.npz"), "frozen U cache hash")

    def final_checks(self):
        self.stage = "final refits and predictions"
        candidates = {c["name"]: c for c in self.p["candidates"]}
        chosen = candidates[self.selection["winner"]["candidate"]]
        epochs = self.selection["winner"]["refit_epochs"]
        plans = []
        for seed in self.p["confirmation_seeds"]:
            plans += [dict(candidate=chosen, seed=seed, epochs=epochs, role="selected"),
                      dict(candidate=candidates["original"], seed=seed, epochs=epochs, role="matched_original")]
            if chosen["ssl"]:
                counterpart = "detail_ema" if chosen["mode"] == "detail" else "ema"
                plans.append(dict(candidate=candidates[counterpart], seed=seed, epochs=epochs, role="matched_supervised_ablation"))
        original_epochs = self.selection["original"]["refit_epochs"]
        if original_epochs != epochs:
            plans.append(dict(candidate=candidates["original"], seed=42, epochs=original_epochs, role="historical_reproduction"))
        close(plans, self.selection["final_plan"], "prespecified final plans")
        results = []
        self.final_metrics = {}
        for plan in plans:
            c, seed, role = plan["candidate"], plan["seed"], plan["role"]
            out = self.run_dir(self.prefix + "_" + role + "_" + c["name"] + "_seed" + str(seed))
            self.completeness(out, c, seed, role)
            close(read(out / "artifacts/selection.json"), self.selection, "run frozen selection")
            metric = read(out / "metrics.json")
            fit = read(out / "artifacts/refit.json")
            check(metric["role"] == role and metric["status"] == "completed", "final role/status")
            close(metric["refit"], fit, "refit record")
            check(fit["epochs_ran"] == plan["epochs"] and fit["train_people"] == self.p["source_people"]
                  and fit["validation_person"] is None, "final fixed epoch/split")
            u_stats = self.curves(fit, c, seed)
            self.check_csv_curves(out, fit["curves"])
            check(sha(out / "checkpoints/last.pt") == self.frozen["final_checkpoints"][str(out)], "final checkpoint pre-test hash")
            checkpoint = self.checkpoint(out / "checkpoints/last.pt", c, seed, self.p["source_people"], None,
                                         plan["epochs"], fit["steps"])
            source_out = self.run_dir(self.prefix + "_source_" + c["name"] + "_seed42")
            check(sha(out / "checkpoints/best_val.pt") == sha(source_out / "checkpoints/best_val.pt"), "final best_val is source selection copy")
            best = load_checkpoint(out / "checkpoints/best_val.pt")
            check(best["seed"] == 42 and best["checkpoint_role"] == "inner_validation"
                  and best["validation_person"] in self.p["source_people"], "best_val provenance seed42")
            del best
            with np.load(out / "predictions/test_predictions.npz") as z:
                y, prediction, probability, t = z["labels"], z["predictions"], z["probabilities"], z["timestamp_ms"]
                for saved, original in [("labels", "y"), ("timestamp_ms", "t"), ("start", "start")]:
                    check(np.array_equal(z[saved], self.data["eval"]["甲"][original]), "matched Liu support")
                ids = z["start"][:, None] + np.arange(400)
                check(np.array_equal(ids, z["sample_ids"]) and np.unique(t).size == t.size, "test sample identity")
                check(probability.shape == y.shape + (4,) and np.isfinite(probability).all()
                      and np.allclose(probability.sum(-1), 1., atol=2e-6), "prediction probabilities")
                check(np.array_equal(probability.argmax(-1), prediction), "final argmax")
                actual = points(y, prediction)
                for key, value in actual.items():
                    close(value, metric[key], "final metric/" + key)
                temporal = self.temporal.evaluate(y, prediction, t)
                close(temporal, metric["temporal"], "all temporal metrics")
                close(temporal, read(out / "artifacts/temporal_metrics.json"), "saved temporal metrics")
                close(actual["per_class"], read(out / "artifacts/per_class_metrics.json"), "per class file")
                valid = y >= 0
                with (out / "predictions/test_predictions.csv").open(encoding="utf-8-sig") as f:
                    csv_rows = list(csv.DictReader(f))
                check(len(csv_rows) == int(valid.sum()) == self.access["test_points"], "prediction CSV count")
                for row, (w, j) in zip(csv_rows, zip(*np.where(valid))):
                    check(row["subject_id"] == "甲" and row["split"] == "outer_test" and row["run_id"] == out.name
                          and row["checkpoint"] == str(out / "checkpoints/last.pt"), "prediction CSV provenance")
                    check(int(row["sample_id"]) == ids[w, j] and int(row["ground_truth"]) == y[w, j]
                          and int(row["prediction"]) == prediction[w, j], "prediction CSV values")
                    close(float(row["timestamp_ms"]), t[w, j], "CSV timestamp")
                    for k in range(4):
                        close(float(row["p" + str(k)]), probability[w, j, k], "CSV probability")
                with np.load(out / "artifacts/test_embeddings.npz") as emb:
                    check(emb["embeddings"].shape == (int(valid.sum()), 288 if c["mode"] == "detail" else 256)
                          and np.isfinite(emb["embeddings"]).all(), "saved embeddings")
                    check(np.array_equal(emb["labels"], y[valid]) and np.array_equal(emb["sample_ids"], ids[valid]), "embedding support")
            check(metric["label_fraction"] == 1. and not metric["july_used"] and metric["outer_test"] == "甲", "final data declaration")
            for key in ["base_initialization_sha256", "labeled_order_sha256", "initial_supervised_logits_sha256"]:
                record_key = "base_initial_state_sha256" if key == "base_initialization_sha256" else key
                check(checkpoint[key] == fit[record_key], "fit/checkpoint hash " + key)
            del checkpoint
            self.final_metrics[(role, seed)] = metric
            results.append(dict(run_id=out.name, role=role, candidate=c["name"], seed=seed,
                                macro_f1=metric["macro_f1"], balanced_accuracy=metric["balanced_accuracy"], accuracy=metric["accuracy"],
                                f1_at_25=metric["temporal"]["segmental"]["f1_at_25"]["f1"], epochs=fit["epochs_ran"],
                                updates=fit["steps"], trainable_parameters=fit["trainable_parameters"],
                                peak_allocated_mib=fit["peak_allocated_mib"], refit_seconds=fit["elapsed_seconds"], checkpoint=metric["checkpoint"]))
            self.run_results[out.name] = dict(role=role, seed=seed, metrics_recomputed=True,
                                              temporal_metrics_recomputed=True, checkpoint_hash_verified=True,
                                              best_val_role="seed42_source_inner_validation", u_rollout=u_stats)
        close(results, self.summary["results"], "summary final table")
        with (self.exp / "final_results.csv").open(encoding="utf-8-sig") as f:
            csv_results = list(csv.DictReader(f))
        check(len(csv_results) == len(results), "final CSV row count")
        for actual, expected in zip(csv_results, results):
            for key, value in expected.items():
                if isinstance(value, (int, float)):
                    close(float(actual[key]), value, "final CSV/" + key)
                else:
                    check(actual[key] == value, "final CSV/" + key)
        check(set(self.frozen["final_checkpoints"]) == {str(self.run_dir(r["run_id"])) for r in results}, "all final checkpoints frozen")
        for seed in self.p["confirmation_seeds"]:
            selected = self.final_metrics[("selected", seed)]
            for role in ["matched_original"] + (["matched_supervised_ablation"] if chosen["ssl"] else []):
                control = self.final_metrics[(role, seed)]
                for key in ["epochs_ran", "steps", "labeled_windows", "steps_per_epoch", "base_initial_state_sha256", "labeled_order_sha256", "initial_supervised_logits_sha256"]:
                    check(selected["refit"][key] == control["refit"][key], "paired final " + key)
            if chosen["ssl"]:
                control = self.final_metrics[("matched_supervised_ablation", seed)]
                for i in range(min(self.p["warmup_epochs"], epochs)):
                    for key in ["warmup_student_sha256", "warmup_teacher_sha256"]:
                        check(selected["refit"]["curves"][i][key] == control["refit"]["curves"][i][key], "paired final warmup exact")

    def historical_check(self):
        self.stage = "historical reproduction"
        original = next((m for m in self.final_metrics.values() if m["seed"] == 42
                         and m["candidate"] == "original" and m["refit"]["epochs_ran"] == 4), None)
        if original is None:
            check("status" in self.summary["historical_reproduction"], "missing historical explanation")
            return dict(status="not_claimed", reason=self.summary["historical_reproduction"]["status"])
        old_dir = self.run_dir(self.p["historical_full_label_run"])
        old = load_checkpoint(old_dir / "checkpoints/last.pt")
        new = load_checkpoint(original["checkpoint"])
        exact = all(torch.equal(value, new["model_state_dict"]["base." + key]) for key, value in old["model_state_dict"].items())
        check(exact, "historical original weights failed to reproduce")
        with np.load(old_dir / "predictions/test_predictions.npz") as a, np.load(self.run_dir(original["run_id"]) / "predictions/test_predictions.npz") as b:
            check(np.array_equal(a["probabilities"], b["probabilities"]), "historical probabilities failed to reproduce")
        old_metric = read(old_dir / "metrics.json")["macro_f1"]
        close(old_metric, original["macro_f1"], "historical metric")
        expected = dict(weights_exact=True, probabilities_exact=True, historical_macro_f1=old_metric, current_macro_f1=original["macro_f1"])
        close(expected, self.summary["historical_reproduction"], "historical reproduction report")
        return expected

    def perform(self):
        self.data_checks()
        self.freeze_checks()
        pre_dir = self.run_dir(self.prefix + "_preflight_seed42")
        self.completeness(pre_dir, {}, 42, "preflight")
        pre = read(pre_dir / "metrics.json")
        check(pre["status"] == "passed" and not pre["outer_labels_parsed"], "preflight status")
        for key in ["base_initialization_exact", "zero_raw_branch_logits_exact", "raw_dropout_preserves_base_global_rng",
                    "ema_startup_and_update_math_exact", "ema_buffers_copied", "teacher_detached",
                    "kl_mask_and_total_denominator", "empty_mask_zero_loss_and_gradients", "deterministic_gradients_exact",
                    "checkpoint_reload_logits_exact", "amplitude_augmentation_repeatable", "embeddings_shapes_verified"]:
            check(pre[key] is True, "preflight invariant: " + key)
        check(load_checkpoint(pre_dir / "checkpoints/last.pt")["checkpoint_role"] == "untrained_preflight", "preflight checkpoint role")
        self.source_checks()
        self.final_checks()
        reproduction = self.historical_check()
        with (self.root / "experiments/experiment_registry.csv").open(encoding="utf-8-sig") as f:
            registry = list(csv.DictReader(f))
        for run_id, details in self.run_results.items():
            matches = [r for r in registry if r["run_id"] == run_id]
            status = "completed_source_only" if details["role"] == "source_selection" else "completed"
            check(matches and matches[-1]["status"] == status, "registry status: " + run_id)
        pre_registry = [r for r in registry if r["run_id"] == pre_dir.name]
        check(pre_registry and pre_registry[-1]["status"] == "completed", "preflight registry")
        return dict(status="passed", audited_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                    audit_mode="CPU saved-artifact verification; no model inference or training",
                    source_selection_recomputed=True, source_ranking_and_median_epochs_verified=True,
                    source_only_last_checkpoint_role="last_source_fold_inner_validation",
                    final_last_checkpoint_role="outer_refit_evaluated_on_Liu",
                    final_best_val_role="seed42_source_inner_validation_for_every_confirmation_seed",
                    all_final_checkpoints_frozen_before_current_outer_access=True,
                    source_files_and_snapshots_verified=self.sources_verified,
                    matched_three_seed_labeled_budget_initialization_order_verified=True,
                    matched_ssl_warmup_verified=True, source_curves_and_final_u_rollout_verified=True,
                    required_run_artifacts_and_registry_verified=True, GPU_precision_and_determinism_records_verified=True,
                    source_and_test_point_metrics_recomputed=True, all_final_temporal_metrics_recomputed=True,
                    historical_reproduction=reproduction, unlabeled=self.u_checks, runs=self.run_results,
                    exploratory_prior_Liu_results_seen=True, test_points=self.access["test_points"], july_used=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/kayak-lab/SLIP/kayak"))
    parser.add_argument("--experiment", type=Path)
    args = parser.parse_args()
    exp = args.experiment or args.root / "experiments/kayakphase_full_improve/20261030_full_label"
    auditor = None
    try:
        auditor = Audit(args.root, exp)
        result = auditor.perform()
    except BaseException:
        result = dict(status="failed", stage=auditor.stage if auditor else "initialization", traceback=traceback.format_exc())
        if exp.is_dir():
            (exp / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        raise
    (exp / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=result["status"], runs=len(result["runs"]),
                         source_files_verified=result["source_files_and_snapshots_verified"],
                         historical_reproduction=result["historical_reproduction"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
