import numpy as np
from scipy.signal import resample_poly, firwin

GRID = 35 + 80 * np.arange(50)
TAPS = firwin(101, 0.2, window=("kaiser", 5.0))


def starts(t, seg, y, stride):
    dt = np.diff(t)
    cuts = np.r_[
        0, 1 + np.flatnonzero((dt <= 0) | (dt > 15) | (np.diff(seg) != 0)), len(t)
    ]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        assert np.allclose(dt[a : b - 1], 10, atol=0.001, rtol=0)
        out.extend(
            i for i in range(a, b - 399, stride) if (y[i : i + 400] >= 0).sum() >= 380
        )
    return np.array(out, dtype=int)


def downsample(x):
    assert x.shape[1:] == (400, 6)
    x = x.astype(np.float64)
    x[:, :, :3] /= 9.8
    return resample_poly(x, 1, 5, axis=1, window=TAPS, padtype="reflect").astype(
        "float32"
    )


def align(x, centers):
    assert x.shape[-1] == len(centers) and np.all(np.diff(centers) > 0)
    if np.array_equal(centers, GRID):
        return x
    pos = np.interp(GRID, centers, np.arange(len(centers)))
    lo = pos.astype(int)
    return (
        x[..., lo] * (1 - (pos - lo)) + x[..., np.ceil(pos).astype(int)] * (pos - lo)
    ).astype("float32")
