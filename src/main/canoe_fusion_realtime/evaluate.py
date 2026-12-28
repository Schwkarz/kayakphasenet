"""Score frozen C1 predictions only after replay; no NK data enters detection.

Run with no arguments from any directory.  metrics.csv evaluates the established
2 s NK grid.  event_audit.csv checks the delivery protocol for accepted events.
event_rates.csv samples NK at actual publication times, which may differ per
method.  Neither comparison establishes true stroke-level recall or precision.
"""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/canoe_fusion_realtime_v1"
OLD = ROOT / "runs/20261216_canoe_derivative_v1"
GRID = ROOT / "outputs/canoe_cadence_all_comparisons/aligned_2s.csv"
ONLINE = ROOT / "runs/20261103_canoe_stroke_online_v1"
RECORDS = ROOT / "runs/20261031_canoe_cadence_v1"
WATCHES = ("w1", "w2", "w3")
MODES = ("guard100", "base", "phase", "litegyro", "light", "guarded")
FIELDS = ("raw", "display")


def validate(condition, message):
    if not condition:
        raise ValueError(message)


def packet_times(watch):
    """Right interpolation support must be available on both channels."""
    packets = pd.read_csv(RECORDS / watch / "packets.csv")
    with np.load(ONLINE / f"artifacts/{watch}_causal.npz") as frozen:
        times, gyro = frozen["t"], frozen["available_s"]
    ends = packets.watch_time_s.to_numpy()
    starts = np.r_[0, ends[:-1]]
    n = packets.n_acc.to_numpy()
    stamps = np.concatenate([np.linspace(a, b, k, endpoint=False)
                             for a, b, k in zip(starts, ends, n) if k])
    idx = np.minimum(np.searchsorted(stamps, times), len(stamps) - 1)
    accel = np.repeat(ends, n)[idx]
    return gyro, np.maximum(gyro, accel)


def audit(u, events, available, label):
    """Check the ordered stream, retaining multiple strokes in one packet."""
    validate(u.publish_s.is_monotonic_increasing, f"{label} unordered updates")
    s = u[u.kind == "stroke"].copy().reset_index(drop=True)
    validate(len(s) > 0, f"{label} empty event stream")
    if "confirm_s" not in s:
        s["confirm_s"] = s.sample_s
    check = ["peak_sample_s", "confirm_s", "publish_s", "axis", "interval_s",
             "raw_spm", "display_spm", "expiry_s"]
    validate(np.isfinite(s[check].to_numpy()).all(), f"{label} incomplete stroke")
    validate((s.peak_sample_s.diff().dropna() > 0).all(), f"{label} repeated or unordered peak")
    validate(((s.interval_s >= .6 - 1e-8) & (s.interval_s <= 4 + 1e-8)).all(),
             f"{label} interval outside C1 limits")
    validate(np.allclose(s.raw_spm, 60 / s.interval_s, rtol=1e-7), f"{label} raw value mismatch")
    validate((s.expiry_s >= s.publish_s).all(), f"{label} expired at publication")
    validate((s.confirm_s + 1e-8 >= s.peak_sample_s).all(), f"{label} negative confirmation delay")
    idx = np.rint(s.confirm_s.to_numpy() * 100).astype(int)
    validate((idx >= 0).all() and (idx < len(available)).all(), f"{label} confirmation off grid")
    validate(np.allclose(idx / 100, s.confirm_s, rtol=0, atol=1e-7), f"{label} invalid sample times")
    validate(np.allclose(s.publish_s, available[idx], rtol=0, atol=1e-7),
             f"{label} published before or after first available packet")
    if events is not None:
        accepted = events[events.status == "stroke"].reset_index(drop=True)
        validate(len(accepted) == len(s), f"{label} accepted and published counts differ")
        for col in ["peak_sample_s", "publish_s", "axis", "raw_spm", "interval_s", "display_spm",
                    "sample_s", "confirm_s"]:
            if col in accepted and col in s:
                validate(np.allclose(accepted[col], s[col], rtol=0, atol=1e-7),
                         f"{label} accepted vs published {col} mismatch")
        validate("peak_sample_s" in accepted, f"{label} missing event identifier")
    s["decision"] = s.confirm_s - s.peak_sample_s
    s["packet_wait"] = s.publish_s - s.confirm_s
    s["total"] = s.publish_s - s.peak_sample_s
    return s


def at_grid(u, t):
    idx = np.searchsorted(u.publish_s, t, side="right") - 1
    safe = np.maximum(idx, 0)
    valid = (idx >= 0) & (t <= u.expiry_s.to_numpy()[safe])
    return {f: np.where(valid, u[f + "_spm"].to_numpy()[safe], np.nan) for f in FIELDS}


def match_nk(strokes, watch):
    """Same time and quality filters as the November event diagnostic."""
    nk = pd.read_csv(RECORDS / watch / "nk_gps_matched.csv")
    blocks = pd.read_csv(RECORDS / watch / "alignment_blocks.csv")
    g = pd.read_csv(ONLINE / f"predictions/{watch}_comparison.csv")
    t = strokes.publish_s.to_numpy()
    active = np.interp(t, g.watch_time_s, g.speed_mps) >= 1.5
    nearest = np.full(len(t), np.nan)
    n = np.zeros(len(t), dtype=int)
    for b in blocks[(blocks.gps_p90_m <= 15) & (blocks.rows >= 5)].itertuples():
        ix = np.flatnonzero(active & (t >= b.watch_start_s) & (t <= b.watch_end_s))
        if not len(ix):
            continue
        group = nk[nk.block == b.block]
        n[ix] += 1
        distance = abs(t[ix, None] - group.watch_time_s.to_numpy()[None, :])
        j = distance.argmin(axis=1)
        nearest[ix] = np.where(distance.min(axis=1) <= 2, group.nk_spm.to_numpy()[j], np.nan)
    return np.where((n == 1) & (nearest > 0), nearest, np.nan)


def populations(frame):
    yield "all", frame
    yield from frame.groupby("watch", sort=False)


def summarize(data, streams):
    stats, pairs, latency, rates = [], [], [], []
    methods = [m + "_" + f for m in MODES for f in FIELDS]
    for name, g in populations(data):
        common = g[methods].notna().all(axis=1)
        ref = g.nk_nearest_spm
        for method in methods:
            y = g[method]
            err = abs(y - ref)
            ratio = y / ref
            stats.append(dict(group=name, method=method, n=len(g), valid=y.count(),
                              coverage=100*y.notna().mean(), mae=err.mean(),
                              mape=100*(err/ref).mean(), p95=err.quantile(.95),
                              half=ratio.between(.45, .60).sum(), double=ratio.between(1.7, 2.3).sum(),
                              large5=(err > 5).sum(), common=common.sum(),
                              common_mae=err[common].mean(), common_mape=100*(err[common]/ref[common]).mean()))
            base = g["guard100_" + method.rsplit("_", 1)[1]]
            valid = base.notna() & y.notna()
            delta = err - abs(base - ref)
            pairs.append(dict(group=name, method=method, paired=valid.sum(),
                              lost=(base.notna() & y.isna()).sum(), gained=(base.isna() & y.notna()).sum(),
                              changed=(valid & ~np.isclose(y, base, atol=1e-7, rtol=0)).sum(),
                              better=(delta < -1e-7).sum(), worse=(delta > 1e-7).sum(),
                              paired_delta_mae=delta.mean(), paired_delta_mape=100*(delta/ref).mean(),
                              removed_large5=((abs(base-ref) > 5) & (err <= 5)).sum(),
                              new_large5=((abs(base-ref) <= 5) & (err > 5)).sum()))
    for name, g in populations(streams):
        for mode, s in g.groupby("mode", sort=False):
            row = dict(group=name, mode=mode, strokes=len(s))
            for c in ["decision", "packet_wait", "total"]:
                for q in [.5, .95]:
                    row[f"{c}_p{int(q*100)}_s"] = s[c].quantile(q)
            latency.append(row)
            for f in FIELDS:
                error = abs(s[f + "_spm"] - s.nk_at_publish)
                rates.append(dict(group=name, method=mode+"_"+f, emitted=len(s),
                                  with_nk=error.count(), mae=error.mean(),
                                  mape=100*(error/s.nk_at_publish).mean(), large5=(error > 5).sum()))
    return dict(metrics=pd.DataFrame(stats), paired=pd.DataFrame(pairs),
                latency=pd.DataFrame(latency), event_rates=pd.DataFrame(rates))


def main(out=OUT):
    grid = pd.read_csv(GRID)
    data = grid.loc[grid.eligible, ["watch", "watch_time_s", "block", "nk_nearest_spm"]].copy()
    validate(data.groupby("watch").size().to_dict() == dict(w1=746, w2=512, w3=541)
             and (data.nk_nearest_spm > 0).all(), "Changed NK evaluation population")
    audits, streams = [], []
    for w in WATCHES:
        flag = data.watch == w
        gyro, both = packet_times(w)
        prior = None
        for m in MODES:
            old = m == "guard100"
            u = pd.read_csv((OLD if old else out) / f"{w}_{m}.csv")
            e = None if old else pd.read_csv(out / f"{w}_{m}_events.csv")
            s = audit(u, e, gyro if old else both, f"{w}_{m}")
            if old:
                prior = s
            keys = ["peak_sample_s", "publish_s", "raw_spm", "display_spm"]
            same_stream = len(s) == len(prior) and np.allclose(s[keys], prior[keys], atol=1e-7, rtol=0)
            audits.append(dict(watch=w, mode=m, accepted=(np.nan if old else (e.status == "stroke").sum()),
                               published=len(s), first_available=len(s), distinct_packets=s.publish_s.nunique(),
                               extra_strokes_in_same_packet=s.publish_s.duplicated().sum(),
                               event_log_verified=not old, same_as_guard100=same_stream,
                               extra_acc_wait_samples=(both > gyro + 1e-8).sum()))
            s["watch"], s["mode"] = w, m
            s["nk_at_publish"] = match_nk(s, w)
            streams.append(s)
            vals = at_grid(u, data.loc[flag, "watch_time_s"].to_numpy())
            for f, arr in vals.items():
                data.loc[flag, m + "_" + f] = arr
    original = pd.read_csv(OLD / "evaluation.csv")
    validate(data.watch.tolist() == original.watch.tolist(), "Baseline order changed")
    for field in ["watch_time_s", "nk_nearest_spm", "guard100_raw", "guard100_display"]:
        validate(np.allclose(data[field], original[field], equal_nan=True, rtol=0, atol=1e-7),
                 f"Historical baseline {field} mismatch")
    streams = pd.concat(streams, ignore_index=True)
    tables = summarize(data, streams)
    tables.update(evaluation=data, event_audit=pd.DataFrame(audits), stroke_rates=streams)
    for key, df in tables.items():
        df.to_csv(out / (key + ".csv"), index=False)
    for key in ["metrics", "latency", "event_rates", "paired"]:
        frame = tables[key]
        print(key, frame[frame.group == "all"].round(4).to_string(index=False), sep="\n")
    print(tables["event_audit"].to_string(index=False))


if __name__ == "__main__":
    main()
