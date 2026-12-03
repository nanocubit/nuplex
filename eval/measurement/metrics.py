from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .registry import METRIC_REGISTRY_SHA256
from .types import (
    FACE_TOKEN_CHANNELS,
    METRIC_CHANNELS,
    ChannelAvailability,
    MeasurementConfig,
    MeasurementResult,
    StreamStatus,
)
from .validation import validate_stream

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
    deltas_ns = [int(right) - int(left) for left, right in zip(timestamps[:-1], timestamps[1:])]
    if any(delta < 0 for delta in deltas_ns):
        raise ValueError("timestamps_ns must be monotonically non-decreasing")

    channels = x[:, :METRIC_CHANNELS].astype(np.float64, copy=False)
    included = channels[valid]
    if not np.all(np.isfinite(included)):
        raise ValueError("valid frames must contain finite values in channels 0..51")
    tolerance = config.range_tolerance
    if np.any((included < -tolerance) | (included > 1.0 + tolerance)):
        raise ValueError("valid blendshape values must be within the configured range tolerance")
    return channels, np.asarray(deltas_ns, dtype=object), valid


def compute_window_metrics(
    face_tokens: ArrayLike,
    timestamps_ns: ArrayLike,
    valid_mask: ArrayLike,
    config: MeasurementConfig | None = None,
) -> dict[str, np.ndarray]:
    """Compute v0.2 std, P95-P05 range, and RMS velocity vectors of shape [52]."""
    cfg = config or MeasurementConfig()
    channels, deltas_ns, valid = _validate_metric_inputs(face_tokens, timestamps_ns, valid_mask, cfg)
    valid_values = channels[valid]
    if len(valid_values) < 2:
        raise ValueError("std and range require at least two valid frames")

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

    pair_index = np.asarray(pair_indices, dtype=np.intp)
    dt = np.asarray(dt_seconds, dtype=np.float64)[:, None]
    velocities = (channels[pair_index + 1] - channels[pair_index]) / dt
    velocity_rms = np.sqrt(np.mean(np.square(velocities), axis=0, dtype=np.float64))
    return {
        "std": np.asarray(std, dtype=np.float64),
        "range": np.asarray(robust_range, dtype=np.float64),
        "vel": np.asarray(velocity_rms, dtype=np.float64),
    }


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _intersect(start: int, end: int, left: int, right: int) -> tuple[int, int] | None:
    a, b = max(start, left), min(end, right)
    return (a, b) if a < b else None


def _build_windows(
    x: np.ndarray,
    timestamps: np.ndarray,
    frame_valid: np.ndarray,
    config: MeasurementConfig,
) -> list[dict[str, Any]]:
    if len(timestamps) == 0:
        return []
    window_ns = int(round(config.window_s * 1_000_000_000))
    hop_ns = int(round(config.hop_s * 1_000_000_000))
    nominal_ns = int(round(1_000_000_000 / config.min_valid_duration_s)) if False else int(
        round(1_000_000_000 / config._nominal_fps)
    ) if hasattr(config, "_nominal_fps") else 0
    # The nominal interval is supplied by measure_stream via an ephemeral private attr
    # replacement below; standalone helper callers always use the validated fps value.
    if window_ns <= 0 or hop_ns <= 0:
        raise ValueError("window_s and hop_s must resolve to at least one nanosecond")
    nominal_ns = max(1, nominal_ns)
    max_gap_ns = int(config.max_gap_ms * 1_000_000)
    ts_values = [int(value) for value in timestamps]

    # A frame supports the interval up to its neighbor when that interval is not a gap.
    # Across a gap, retain at most one nominal interval after the preceding sample.
    support_intervals: list[tuple[int, int]] = []
    valid_intervals: list[tuple[int, int]] = []
    gap_intervals: list[tuple[int, int]] = []
    for i in range(len(ts_values) - 1):
        left, right = ts_values[i], ts_values[i + 1]
        delta = right - left
        if delta > max_gap_ns:
            gap_intervals.append((left, right))
            support_end = min(left + nominal_ns, right)
        else:
            support_end = right
        if support_end > left:
            support_intervals.append((left, support_end))
            if frame_valid[i] and (delta > max_gap_ns or frame_valid[i + 1]):
                valid_intervals.append((left, support_end))
    tail_start = ts_values[-1]
    tail_end = tail_start + min(nominal_ns, max_gap_ns)
    if tail_end > tail_start:
        support_intervals.append((tail_start, tail_end))
        if frame_valid[-1]:
            valid_intervals.append((tail_start, tail_end))
    stream_end = max((end for _, end in support_intervals), default=ts_values[-1])
    if stream_end <= ts_values[0]:
        return []

    windows: list[dict[str, Any]] = []
    start = ts_values[0]
    while start < stream_end:
        end = start + window_ns
        frame_indices = [i for i, value in enumerate(ts_values) if start <= value < end]
        n_frames = len(frame_indices)
        n_valid_frames = sum(bool(frame_valid[i]) for i in frame_indices)
        frame_fraction = n_valid_frames / n_frames if n_frames else 0.0
        clipped_total = [intersection for a, b in support_intervals
                         if (intersection := _intersect(start, end, a, b)) is not None]
        clipped_valid = [intersection for a, b in valid_intervals
                         if (intersection := _intersect(start, end, a, b)) is not None]
        total_support = sum(b - a for a, b in _merge_intervals(clipped_total))
        valid_segments = _merge_intervals(clipped_valid)
        valid_support = sum(b - a for a, b in valid_segments)
        coverage = valid_support / window_ns
        crosses_gap = any(start < gap_end and end > gap_start for gap_start, gap_end in gap_intervals)

        reason: str | None = None
        metrics: dict[str, np.ndarray] | None = None
        status = "MEASURED"
        if crosses_gap:
            status, reason = "INSUFFICIENT_WINDOW", "window intersects a temporal gap"
        elif n_frames < config.min_window_valid_frames:
            status, reason = "INSUFFICIENT_WINDOW", "too few frames in window"
        elif frame_fraction < config.min_window_valid_fraction:
            status, reason = "INSUFFICIENT_WINDOW", "valid frame fraction below configured minimum"
        elif coverage < config.min_window_temporal_coverage_fraction:
            status, reason = "INSUFFICIENT_WINDOW", "valid temporal coverage below configured minimum"
        else:
            local_idx = np.asarray(frame_indices, dtype=np.intp)
            try:
                metrics = compute_window_metrics(
                    x[local_idx], timestamps[local_idx], frame_valid[local_idx], config
                )
            except ValueError as exc:
                status, reason = "INSUFFICIENT_WINDOW", str(exc)

        windows.append({
            "start_ns": start,
            "end_ns": end,
            "n_frames": n_frames,
            "n_valid_frames": n_valid_frames,
            "valid_frame_fraction": float(frame_fraction),
            "valid_temporal_coverage_fraction": float(min(1.0, coverage)),
            "valid_segments": valid_segments,
            "total_temporal_support_ns": total_support,
            "valid_temporal_support_ns": valid_support,
            "status": status,
            "reason": reason,
            "metrics": metrics,
        })
        start += hop_ns
    return windows


def measure_stream(
    face_tokens: ArrayLike,
    timestamps_ns: ArrayLike,
    fps: float,
    availability: ChannelAvailability,
    face_conf: ArrayLike | None = None,
    config: MeasurementConfig | None = None,
) -> MeasurementResult:
    """Validate a stream, compute eligible windows, and aggregate measured windows."""
    from dataclasses import replace

    cfg = config or MeasurementConfig()
    x = np.asarray(face_tokens)
    ts = np.asarray(timestamps_ns)
    validation = validate_stream(x, ts, fps, availability, face_conf, cfg)
    provenance = dict(validation.provenance)
    provenance.update({
        "fps_nominal": float(fps) if isinstance(fps, (int, float, np.number)) else fps,
        "confidence_supplied": face_conf is not None,
        "duplicate_timestamp_policy": cfg.duplicate_timestamp_policy.value,
        "duplicate_timestamps_dropped": provenance.get("duplicate_timestamps_dropped", 0),
        "max_gap_ns": int(cfg.max_gap_ms * 1_000_000),
        "metric_registry_version": cfg.metric_registry_version,
        "metric_registry_sha256": METRIC_REGISTRY_SHA256,
        "metric_names": sorted(IMPLEMENTED_METRICS),
        "n_windows_total": 0,
        "n_windows_measured": 0,
    })
    validation.provenance = provenance
    if validation.stream_status is not StreamStatus.VALID_STREAM:
        validation.metrics = None
        validation.windows = []
        return validation

    # Apply precisely the same keep-first transform to every per-frame input after
    # validation accepted the stream. This keeps confidence and tokens aligned.
    keep = np.ones(len(ts), dtype=bool)
    ts_python = [int(value) for value in ts]
    if cfg.duplicate_timestamp_policy.value == "keep_first" and len(ts_python) > 1:
        keep[1:] = np.asarray([b != a for a, b in zip(ts_python[:-1], ts_python[1:])], dtype=bool)
    x = x[keep]
    ts = ts[keep]
    if face_conf is not None:
        confidence = np.asarray(face_conf)[keep]
    else:
        confidence = None

    # Recreate frame validity after deduplication using the same v0.2 validation
    # predicates. Unknown channels 52..62 intentionally do not affect metric validity.
    values = x[:, cfg.blendshape_channels].astype(np.float64, copy=False)
    frame_valid = np.all(np.isfinite(values), axis=1)
    frame_valid &= np.all(
        (values >= -cfg.range_tolerance) & (values <= 1.0 + cfg.range_tolerance), axis=1
    )
    if confidence is not None:
        conf = np.asarray(confidence, dtype=np.float64)
        if cfg.face_conf_threshold is not None:
            frame_valid &= conf >= cfg.face_conf_threshold

    window_config = replace(cfg)
    object.__setattr__(window_config, "_nominal_fps", float(fps))
    windows = _build_windows(x, ts, frame_valid, window_config)
    measured = [window for window in windows if window["status"] == "MEASURED"]
    aggregates: dict[str, np.ndarray] | None = None
    if measured:
        aggregates = {
            name: np.stack([window["metrics"][name] for window in measured], axis=0)
            for name in sorted(IMPLEMENTED_METRICS)
        }
    validation.windows = windows
    validation.metrics = aggregates
    validation.provenance.update({
        "n_windows_total": len(windows),
        "n_windows_measured": len(measured),
    })
    return validation


def measure_windows(
    face_tokens: np.ndarray,
    timestamps_ns: np.ndarray,
    valid_mask: np.ndarray,
    config: MeasurementConfig | None = None,
) -> list[dict]:
    """Compatibility wrapper for callers using the original window helper."""
    cfg = config or MeasurementConfig()
    x = np.asarray(face_tokens)
    ts = np.asarray(timestamps_ns)
    valid = np.asarray(valid_mask)
    if len(x) != len(ts) or len(x) != len(valid):
        raise ValueError("input lengths differ")
    if len(ts) < 2:
        return []
    # Preserve the old helper's shape while using actual temporal segmentation.
    return _build_windows(x, ts, valid, cfg)
