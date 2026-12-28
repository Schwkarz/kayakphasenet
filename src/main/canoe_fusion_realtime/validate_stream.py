"""Sample-clock replay checks, independent of packet-arrival and NK evaluation."""
import csv
import sys
from pathlib import Path

import numpy as np

from fusion import Fusion

OUT = Path(__file__).resolve().parents[3] / "runs/canoe_fusion_realtime_v1"
FIELDS = ("peak_sample_s", "confirm_s", "publish_s", "raw_spm", "display_spm", "axis")
MODES = ("base", "phase", "litegyro", "light", "guarded")


def recordings():
    t = np.arange(11000) / 100
    x = np.sin(2 * np.pi * np.cumsum(np.where(t < 60, 25, 40) / 60) / 100)
    yield "step25to40", np.column_stack((.4*x, x, .2*x)), np.column_stack((.3*x, .1*x, 9.81+1.4*x))
    # Fresh tracker for each excerpt. Only compare chunk sizes, not NK accuracy.
    for w, start in (("w1", 3580), ("w2", 3414), ("w3", 3604)):
        idx = slice(start*100, (start+45)*100)
        with np.load(OUT / f"{w}_input.npz") as f:
            yield f"{w}_{start}s", f["gyro"][idx], f["accel"][idx]


def replay(g, a, mode, chunk):
    events, rates, resets = [], [], []
    rng = np.random.default_rng(42)

    def callback(r):
        assert r["confirm_s"] == r["publish_s"] == (tracker.i - 1) / 100
        assert np.isclose(r["raw_spm"], 60 / r["interval_s"], rtol=0, atol=1e-10)
        assert events[-1]["status"] == "stroke"
        assert events[-1]["peak_sample_s"] == r["peak_sample_s"]
        rates.append(tuple(r[k] for k in FIELDS))

    tracker = Fusion(mode, callback, events.append, resets.append)
    i = 0
    while i < len(g):
        j = min(i + (chunk or int(rng.integers(1, 204))), len(g))
        tracker.feed(g[i:j], a[i:j])
        i = j
    assert len(rates) == sum(e["status"] == "stroke" for e in events)
    return np.array(rates).reshape(-1, len(FIELDS)), events, resets


def response(table, col):
    # Held output must stay in band for five seconds following a publication.
    t = table[:, 1]
    for i in np.flatnonzero((t >= 60) & (t <= 105)):
        if (abs(table[i:np.searchsorted(t, t[i]+5), col] - 40) <= 2).all():
            return round(t[i] - 60, 3)
    return None


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(modes=MODES):
    checks, steps = [], []
    for name, g, a in recordings():
        for mode in modes:
            ref, events, resets = replay(g, a, mode, 100)
            assert len(ref) > 1
            for chunk in (0, 1):
                np.testing.assert_array_equal(ref, replay(g, a, mode, chunk)[0])
            # Cut once just before the middle callback, then after its last sample.
            cut = round(ref[len(ref)//2, 1]*100)
            for n in (cut, cut+1):
                prefix = replay(g[:n], a[:n], mode, n)[0]
                np.testing.assert_array_equal(ref[ref[:, 1] < n / 100], prefix)
            row = dict(signal=name, mode=mode, outputs=len(ref), first_output_s=ref[0, 1],
                       regular_irregular_single_equal=True, two_prefixes_equal=True,
                       immediate_callbacks=True, first_anchor_s=events[0]["confirm_s"])
            checks.append(row)
            if name == "step25to40":
                assert events[0]["status"] == "anchor" and np.isnan(events[0]["raw_spm"])
                row.update(first_output_spm=ref[0, 3], raw_response_s=response(ref, 3),
                           display_response_s=response(ref, 4), final_raw_spm=ref[-1, 3],
                           harmonic_resets_s="|".join(str(r["sample_s"]) for r in resets
                                                     if r["reason"] == "harmonic_reacquire"))
                steps.extend(dict(mode=mode, **dict(zip(FIELDS, r))) for r in ref)
            print(row, flush=True)
    write("stream_checks", checks)
    write("synthetic_step", steps)


if __name__ == "__main__":
    main(sys.argv[1:] or MODES)
