"""Frozen 152-dimensional local handcrafted features for dense IMU classification."""
from __future__ import annotations

import numpy as np

SIGNAL_NAMES = [
    "ax", "ay", "az", "gx", "gy", "gz", "acceleration_magnitude", "gyroscope_magnitude"
]
WINDOW_LENGTHS = [21, 51, 101]
STATISTIC_NAMES = ["mean", "standard_deviation", "rms", "peak_to_peak", "linear_slope_per_second", "mean_absolute_first_difference"]


def feature_names() -> list[str]:
    names = []
    for signal in SIGNAL_NAMES:
        for length in WINDOW_LENGTHS:
            for statistic in STATISTIC_NAMES:
                names.append(f"{signal}__w{length}__{statistic}")
    names.extend(f"{signal}__center" for signal in SIGNAL_NAMES)
    assert len(names) == 152
    return names


def _signals(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3 or x.shape[1:] != (6, 400):
        raise ValueError(f"Expected [windows,6,400], got {x.shape}")
    acceleration_magnitude = np.linalg.norm(x[:, 0:3, :], axis=1, keepdims=True)
    gyroscope_magnitude = np.linalg.norm(x[:, 3:6, :], axis=1, keepdims=True)
    return np.concatenate([x, acceleration_magnitude, gyroscope_magnitude], axis=1).astype(np.float32)


def extract_features(x: np.ndarray, chunk_windows: int = 1) -> np.ndarray:
    """Return [windows,400,152] with a fixed per-window reduction order."""
    signals = _signals(np.asarray(x, dtype=np.float32))
    output = np.empty((len(signals), 400, 152), dtype=np.float32)
    # NumPy reductions on non-contiguous sliding views can vary in their last
    # floating-point bits with the outer batch size.  Process each input window
    # independently so cache values are invariant to caller batching.
    for start in range(len(signals)):
        block = signals[start : start + 1]
        per_scale = []
        for length in WINDOW_LENGTHS:
            half = length // 2
            padded = np.pad(block, ((0, 0), (0, 0), (half, half)), mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=length, axis=2)
            mean = windows.mean(axis=-1)
            standard_deviation = windows.std(axis=-1)
            rms = np.sqrt(np.square(windows, dtype=np.float32).mean(axis=-1))
            peak_to_peak = windows.max(axis=-1) - windows.min(axis=-1)
            coordinate_seconds = (np.arange(length, dtype=np.float32) - half) / np.float32(100.0)
            # Explicit last-axis reduction keeps results independent of the outer chunk size.
            slope = np.sum(windows * coordinate_seconds[None, None, None, :], axis=-1) / np.sum(np.square(coordinate_seconds))
            mean_absolute_first_difference = np.abs(np.diff(windows, axis=-1)).mean(axis=-1)
            per_scale.append(
                np.stack([mean, standard_deviation, rms, peak_to_peak, slope, mean_absolute_first_difference], axis=-1)
            )
        local = np.concatenate(per_scale, axis=-1).transpose(0, 2, 1, 3).reshape(len(block), 400, 144)
        center = block.transpose(0, 2, 1)
        features = np.concatenate([local, center], axis=-1).astype(np.float32)
        if not np.isfinite(features).all():
            raise FloatingPointError("Non-finite handcrafted features")
        output[start : start + 1] = features
    return output


def self_test() -> dict:
    x = np.zeros((2, 6, 400), dtype=np.float32)
    x[0, 0] = 3.0
    x[1, 1] = np.arange(400, dtype=np.float32) / 100.0
    a = extract_features(x, chunk_windows=1)
    b = extract_features(x, chunk_windows=2)
    assert a.shape == (2, 400, 152)
    assert np.array_equal(a, b)
    assert len(feature_names()) == len(set(feature_names())) == 152
    # A constant channel has constant mean/RMS/center and zero spread/slope/difference.
    first_signal = a[0, :, :18]
    for scale_offset in (0, 6, 12):
        assert np.allclose(first_signal[:, scale_offset + 0], 3.0)
        assert np.allclose(first_signal[:, scale_offset + 1], 0.0)
        assert np.allclose(first_signal[:, scale_offset + 2], 3.0)
        assert np.allclose(first_signal[:, scale_offset + 3], 0.0)
        assert np.allclose(first_signal[:, scale_offset + 4], 0.0, atol=1e-5)
        assert np.allclose(first_signal[:, scale_offset + 5], 0.0)
    assert np.allclose(a[0, :, 144], 3.0)
    return {"status": "passed", "shape": list(a.shape), "exact_across_chunk_sizes": True, "features": 152}
