from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .types import FACE_TOKEN_CHANNELS, METRIC_CHANNELS, MeasurementConfig

IMPLEMENTED_METRICS = {"std", "range", "vel"}


def _validate_metric_inputs(
    face_tokens: ArrayLike,
    timestamps_ns: ArrayLike,
    valid_mask: ArrayLike,
    config: MeasurementConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        x = np.asarray(face_tokens)
        timestamps = np.asarray(timestamps_ns)
        valid = np.asarray(valid_mask)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"inputs cannot be converted to arrays: {exc}") from exc

    if x.ndim != 2 or x.shape[1] != FACE_TOKEN_CHANNELS:
        raise ValueError(f"face_tokens must have shape [T,{FACE_TOKEN_CHANNELS}]")
    if x.dtype.kind not in "iuf":
        raise ValueError("face_tokens must have a real numeric dtype")
    n_frames = x.shape[0]

    if timestamps.ndim != 1 or timestamps.shape != (n_frames,):
        raise ValueError("timestamps_ns must have shape [T]")
    if timestamps.dtype.kind != "i":
        raise ValueError("timestamps_ns must have a signed integer dtype")
    if valid.ndim != 1 or valid.shape != (n_frames,) or valid.dtype.kind != "b":
        raise ValueError("valid_mask must be a boolean array with shape [T]")

    if n_frames == 0:
        raise ValueError("at least two frames are required for Measurement metrics")

    # Python integer subtraction prevents signed int64 overflow at extreme endpoints.
    deltas_ns = [int(right) - int(left) for left, right in zip(timestamps[:-1], timestamps[1:])]
    if any(delta < 0 for delta in deltas_ns):
        raise ValueError("timestamps_ns must be monotonically non-decreasing")

    channels = x[:, :METRIC_CHANNELS].astype(np.float64, copy=False)
    # Invalid-mask frames are intentionally not inspected: their values must not be
    # imputed or allowed to affect a metric. Every included frame must be usable.
    included = channels[valid]
    if not np.all(np.isfinite(included)):
        raise ValueError("valid frames must contain finite values in channels 0..51")
    tol = config.range_tolerance
    if np.any((included < -tol) | (included > 1.0 + tol)):
        raise ValueError("valid blendshape values must be within the configured range tolerance")
    return channels, np.asarray(deltas_ns, dtype=object), valid


def compute_window_metrics(
    face_tokens: ArrayLike,
    timestamps_ns: ArrayLike,
    valid_mask: ArrayLike,
    config: MeasurementConfig | None = None,
) -> dict[str, np.ndarray]:
    """Compute Measurement v0.2 std, P95-P05 range, and RMS velocity.

    Outputs are float64 vectors of shape ``[52]``. Invalid frames are not imputed.
    Velocity uses only pairs that were adjacent in the original input and for which
    both frames are valid and actual timestamp ``dt`` is positive and within
    ``config.max_gap_ms``. Insufficient inputs raise ``ValueError`` rather than
    returning fabricated zero metrics.
    """
    cfg = config or MeasurementConfig()
    channels, deltas_ns, valid = _validate_metric_inputs(
        face_tokens, timestamps_ns, valid_mask, cfg
    )
    valid_values = channels[valid]
    if len(valid_values) < 2:
        raise ValueError("std and range require at least two valid frames")

    # Values are range-bounded, so float64 centering and squaring are well-conditioned.
    std = np.std(valid_values, axis=0, ddof=0, dtype=np.float64)
    low = np.quantile(valid_values, 0.05, axis=0, method="linear")
    high = np.quantile(valid_values, 0.95, axis=0, method="linear")
    robust_range = high - low

    max_gap_ns = cfg.max_gap_ms * 1_000_000.0
    pair_indices: list[int] = []
    dt_seconds: list[float] = []
    for i, delta_ns in enumerate(deltas_ns):
        delta = int(delta_ns)
        if valid[i] and valid[i + 1] and delta > 0 and delta <= max_gap_ns:
            pair_indices.append(i)
            dt_seconds.append(delta / 1_000_000_000.0)
    if not pair_indices:
        raise ValueError("vel requires at least one adjacent valid pair within max_gap_ms")

    pair_indices_array = np.asarray(pair_indices, dtype=np.intp)
    dt = np.asarray(dt_seconds, dtype=np.float64)[:, None]
    differences = channels[pair_indices_array + 1] - channels[pair_indices_array]
    velocities = differences / dt
    velocity_rms = np.sqrt(np.mean(np.square(velocities), axis=0, dtype=np.float64))

    return {
        "std": np.asarray(std, dtype=np.float64),
        "range": np.asarray(robust_range, dtype=np.float64),
        "vel": np.asarray(velocity_rms, dtype=np.float64),
    }


def measure_windows(
    face_tokens: np.ndarray,
    timestamps_ns: np.ndarray,
    valid_mask: np.ndarray,
    config: MeasurementConfig | None = None,
) -> list[dict]:
    """Legacy window wrapper; window scheduling is not part of the metric kernel."""
    cfg = config or MeasurementConfig()
    x = np.asarray(face_tokens)
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    valid = np.asarray(valid_mask, dtype=bool)
    if len(x) != len(ts) or len(x) != len(valid):
        raise ValueError("input lengths differ")
    if len(ts) < 2:
        return []
    start_ns = int(ts[0])
    end_ns = int(ts[-1])
    win_ns = int(cfg.window_s * 1e9)
    hop_ns = int(cfg.hop_s * 1e9)
    results = []
    cursor = start_ns
    while cursor + win_ns <= end_ns + 1:
        left = int(np.searchsorted(ts, cursor, side="left"))
        right = int(np.searchsorted(ts, cursor + win_ns, side="left"))
        if right - left >= 2:
            local_ts = ts[left:right]
            local_x = x[left:right]
            local_valid = valid[left:right]
            try:
                metrics = compute_window_metrics(local_x, local_ts, local_valid, cfg)
                results.append({"start_ns": cursor, "end_ns": cursor + win_ns,
                                "n_frames": right-left, "metrics": metrics})
            except ValueError:
                pass
        cursor += hop_ns
    return results
