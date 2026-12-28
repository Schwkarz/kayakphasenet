"""One seed, one development split only. Entry point is the guarded launcher."""
import csv, time
from time import perf_counter as clock
from protocol import *
from encoders import digest
from inputs import prepare
from head import FrozenTokenTCN
from torch.nn import functional as F


def rng():
    alg, keys, pos, has, cached = np.random.get_state()
    return dict(
        cpu=torch.get_rng_state(),
        gpu=torch.cuda.get_rng_state(),
        python=random.getstate(),
        numpy=(alg, keys.tolist(), pos, has, cached),
    )


def restore(path, head, opt, sched):
    state = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(state["model_state_dict"])
    opt.load_state_dict(state["optimizer_state_dict"])
    sched.load_state_dict(state["scheduler_state_dict"])
    r = state["rng"]
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["cpu"])
    torch.cuda.set_rng_state(r["gpu"])
    return state


def update(head, opt, x, y, w):
    head.train()
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(
        head(x).transpose(1, 2).reshape(-1, 4),
        y.reshape(-1),
        weight=w,
        ignore_index=-100,
    )
    assert torch.isfinite(loss)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        head.parameters(), cfg["clip"], error_if_nonfinite=True
    )
    assert norm > 0
    opt.step()
    return float(loss.detach()), float(norm)


@torch.inference_mode()
def predict(head, x):
    head.eval()
    return (
        torch.cat([head(batch).softmax(1).transpose(1, 2) for batch in x.split(32)])
        .cpu()
        .numpy()
    )


def fit(out, branch, rows):
    start = clock()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    encoder, info = None, dict(cache=cfg["feature_reference"])
    data, feature_time = prepare(branch, encoder, rows, out)
    v = data[-1]
    x, y = [
        torch.from_numpy(np.concatenate([d[k] for d in data[:2]])).cuda()
        for k in ("features", "y")
    ]
    vx = torch.from_numpy(v["features"]).cuda()
    yy = y[y >= 0]
    counts = torch.bincount(yy, minlength=4)
    assert (counts > 0).all()
    w = yy.numel() / (4 * counts.float())
    dim = x.shape[1]
    ck = out / "checkpoints"

    def initialize():
        reset(cfg["seed"])
        head = FrozenTokenTCN(dim).cuda()
        opt = torch.optim.AdamW(
            head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        return head, opt, sched

    def save(path, e, step, metric):
        torch.save(
            dict(
                model_state_dict=head.state_dict(),
                optimizer_state_dict=opt.state_dict(),
                scheduler_state_dict=sched.state_dict(),
                epoch=e,
                global_step=step,
                metric=metric,
                config=dict(cfg, branch=branch),
                seed=cfg["seed"],
                rng=rng(),
                class_weights=w,
                dim=dim,
                stale=stale,
                best=best,
                best_epoch=best_epoch,
            ),
            path,
        )

    head, opt, sched = initialize()
    stale = best_epoch = 0
    best = -1.0
    initial = digest(head)
    loss, grad = update(head, opt, x[:16], y[:16], w)
    assert digest(head) != initial
    probe = out / "artifacts/probe.pt"
    save(probe, 0, 1, loss)
    # Verify the next dropout mask and optimizer update after a round trip.
    witness = update(head, opt, x[16:32], y[16:32], w)
    end_hash = digest(head)
    head, opt, sched = initialize()
    restore(probe, head, opt, sched)
    assert update(head, opt, x[16:32], y[16:32], w) == witness and end_hash == digest(
        head
    )
    smoke = dict(loss=loss, grad_norm=grad, restored_next_step_exact=True)
    print("probe", smoke, flush=True)
    head, opt, sched = initialize()
    assert digest(head) == initial
    step = 0
    history = []
    order_hashes = []
    write_seconds = 0
    with (out / "metrics.csv").open("w") as log:
        for epoch in range(1, cfg["epochs"] + 1):
            t0 = clock()
            order = torch.randperm(len(x), device="cuda")
            order_hashes.append(
                hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
            )
            losses = []
            for ids in order.split(cfg["batch"]):
                losses.append(update(head, opt, x[ids], y[ids], w)[0])
                step += 1
            lr = opt.param_groups[0]["lr"]
            sched.step()
            torch.cuda.synchronize()
            t1 = clock()
            probs = predict(head, vx)
            met = old.metrics(v["y"], probs.argmax(-1))
            val_loss = F.nll_loss(
                torch.from_numpy(probs).transpose(1, 2).clamp_min(1e-30).log(),
                torch.from_numpy(v["y"]),
                weight=w.cpu(),
                ignore_index=-100,
            )
            assert torch.isfinite(val_loss)
            row = dict(
                epoch=epoch,
                global_step=step,
                learning_rate=lr,
                train_loss=float(np.mean(losses)),
                val_loss=float(val_loss),
                train_seconds=t1 - t0,
                eval_seconds=clock() - t1,
                **{
                    k: met[k]
                    for k in [
                        "accuracy",
                        "precision",
                        "recall",
                        "weighted_f1",
                        "macro_f1",
                    ]
                }
            )
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            history.append(row)
            writer.writerow(row)
            log.flush()
            print(json.dumps(row), flush=True)
            if met["macro_f1"] > best + 1e-6:
                best = met["macro_f1"]
                best_epoch = epoch
                stale = 0
                before = clock()
                save(ck / "best_val.pt", epoch, step, met)
                write_seconds += clock() - before
                best_probs = probs
            else:
                stale += 1
            if stale >= cfg["patience"]:
                break
    save(ck / "last.pt", epoch, step, met)
    state = restore(ck / "best_val.pt", head, opt, sched)
    probs = predict(head, vx)
    assert np.array_equal(probs, best_probs)
    if encoder is not None:
        info.update(after=digest(encoder))
        assert (
            info["after"] == info["before"]
            and not encoder.training
            and all(p.grad is None for p in encoder.parameters())
        )
    pred = probs.argmax(-1)
    assert len(np.unique(pred[v["y"] >= 0])) > 1
    t0 = clock()
    np.savez(
        out / "predictions/validation.npz",
        subject_id="丁",
        session_id=v["session"],
        sample_index=v["idx"],
        timestamp_ms=v["t"],
        segment=v["seg"],
        valid=v["y"] >= 0,
        ground_truth=v["y"],
        prediction=pred,
        probability=probs,
        split="validation",
        checkpoint="checkpoints/best_val.pt",
        run_id=out.name,
    )
    time_metrics = temporal_scores(
        v["y"], pred, v["t"], v["idx"].ravel(), v["seg"].ravel()
    )
    result = dict(
        **state["metric"],
        temporal=time_metrics,
        run_id=out.name,
        branch=branch,
        epochs=epoch,
        best_epoch=best_epoch,
        seed=cfg["seed"],
        checkpoint="checkpoints/best_val.pt",
        checkpoint_sha=sha(ck / "best_val.pt"),
        encoder=info,
        dimension=dim,
        initial=initial,
        orders=order_hashes,
        head_parameters=sum(p.numel() for p in head.parameters()),
        probe=smoke,
        weights=w.tolist(),
        feature_seconds=feature_time,
        train_seconds=float(np.mean([r["train_seconds"] for r in history])),
        eval_seconds=float(np.mean([r["eval_seconds"] for r in history])),
        best_write_seconds=write_seconds,
        final_eval_save_seconds=clock() - t0,
        elapsed=clock() - start,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        reserved_MiB=torch.cuda.max_memory_reserved() / 2**20
    )
    dump(out / "metrics.json", result)
    return result
