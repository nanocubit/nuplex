from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .types import (
    FACE_TOKEN_CHANNELS,
    METRIC_CHANNELS,
    ChannelAvailability,
    ChannelStatus,
    DuplicateTimestampPolicy,
    MeasurementConfig,
    MeasurementResult,
    StreamStatus,
)


def _invalid_result(reason: str, n: int, n_channels: int = FACE_TOKEN_CHANNELS) -> MeasurementResult:
    return MeasurementResult(
        stream_status=StreamStatus.INVALID_STREAM,
        stream_reason=reason,
        n_valid_frames=0,
        n_total_frames=n,
        valid_frame_fraction=0.0,
        consecutive_invalid_duration_s=0.0,
        channel_statuses=tuple(ChannelStatus.CHANNEL_INVALID for _ in range(n_channels)),
        channel_reasons=tuple(reason for _ in range(n_channels)),
    )


def _empty_insufficient(reason: str, n: int) -> MeasurementResult:
    return MeasurementResult(
        stream_status=StreamStatus.INSUFFICIENT_STREAM,
        stream_reason=reason,
        n_valid_frames=0,
        n_total_frames=n,
        valid_frame_fraction=0.0,
        consecutive_invalid_duration_s=0.0,
        channel_statuses=tuple(
            ChannelStatus.CHANNEL_INSUFFICIENT for _ in range(FACE_TOKEN_CHANNELS)
        ),
        channel_reasons=tuple(reason for _ in range(FACE_TOKEN_CHANNELS)),
    )


def _python_differences_ns(timestamps: np.ndarray) -> list[int]:
    """Subtract signed timestamps as Python ints to avoid int64 wraparound."""
    return [int(right) - int(left) for left, right in zip(timestamps[:-1], timestamps[1:])]


def _longest_invalid_run_ns(
    differences_ns: list[int],
    gaps: list[bool],
    frame_valid: np.ndarray,
) -> int:
    """Longest invalid-frame run duration, never joining across a temporal gap."""
    longest = 0
    run_start: int | None = None
    run_end: int | None = None
    for i, is_valid in enumerate(frame_valid):
        if gaps[i - 1] if i > 0 else False:
            if run_start is not None and run_end is not None:
                longest = max(longest, run_end - run_start)
            run_start = run_end = None
        if not is_valid:
            if run_start is None:
                run_start = i
            run_end = i
        elif run_start is not None:
            longest = max(longest, int(sum(differences_ns[run_start:i])))
            run_start = run_end = None
    if run_start is not None and run_end is not None:
        longest = max(longest, int(sum(differences_ns[run_start:run_end])))
    return longest


def validate_stream(
    face_tokens: ArrayLike,
    timestamps_ns: ArrayLike,
    fps: float,
    availability: ChannelAvailability,
    face_conf: ArrayLike | None = None,
    config: MeasurementConfig | None = None,
) -> MeasurementResult:
    """Strictly validate a 63-channel stream without imputing absent observations.

    ``fps`` is validated as required metadata only. Every temporal quantity is derived
    from the provided timestamps, and intervals larger than ``max_gap_ms`` are excluded.
    """
    cfg = config or MeasurementConfig()
    try:
        x = np.asarray(face_tokens)
        ts = np.asarray(timestamps_ns)
    except (TypeError, ValueError) as exc:
        return _invalid_result(f"inputs cannot be converted to arrays: {exc}", 0)

    if x.ndim != 2 or x.shape[1] != FACE_TOKEN_CHANNELS:
        return _invalid_result(f"face_tokens must have shape [T,{FACE_TOKEN_CHANNELS}]", len(x) if x.ndim else 0)
    original_n = int(x.shape[0])
    if x.dtype.kind not in "iuf" or x.dtype.kind == "b":
        return _invalid_result("face_tokens must have a real numeric dtype", original_n)
    if ts.ndim != 1 or len(ts) != original_n or ts.dtype.kind != "i':
        return _invalid_result("timestamps_ns must be signed integer array with shape [T]", original_n)
    try:
        fps_value = float(fps)
    except (TypeError, ValueError, OverflowError):
        return _invalid_result("fps must be finite and positive", original_n)
    if not math.isfinite(fps_value) or fps_value <= 0:
        return _invalid_result("fps must be finite and positive", original_n)
    if not isinstance(availability, ChannelAvailability):
        return _invalid_result("availability must be a ChannelAvailability", original_n)
    try:
        availability.validate(FACE_TOKEN_CHANNELS)
    except (TypeError, ValueError, AttributeError) as exc:
        return _invalid_result(f"invalid channel availability: {exc}", original_n)

    conf: np.ndarray | None = None
    if face_conf is not None:
        try:
            conf = np.asarray(face_conf)
        except (TypeError, ValueError) as exc:
            return _invalid_result(f"face_conf cannot be converted to an array: {exc}", original_n)
        if conf.ndim != 1 or len(conf) != original_n or conf.dtype.kind not in "iuf":
            return _invalid_result("face_conf must be a real numeric array with shape [T]", original_n)
        conf = conf.astype(np.float64, copy=False)
        if not np.all(np.isfinite(conf)) or np.any((conf < 0.0) | (conf > 1.0)):
            return _invalid_result("face_conf values must be finite and in [0, 1]", original_n)

    if original_n == 0:
        return _empty_insufficient("empty stream", 0)

    # Signed integer timestamps are bounded by int64 for supported NumPy dtypes. Do
    # arithmetic only with Python ints; np.diff(int64) can overflow at the endpoints.
    ts = ts.astype(np.int64, copy=False)
    differences = _python_differences_ns(ts)
    if any(delta < 0 for delta in differences):
        return _invalid_result("timestamps must be monotonically non-decreasing", original_n)
    duplicate_count = sum(delta == 0 for delta in differences)
    if duplicate_count and cfg.duplicate_timestamp_policy is DuplicateTimestampPolicy.REJECT:
        return _invalid_result("duplicate timestamps are rejected by policy", original_n)

    keep = np.ones(original_n, dtype=bool)
    if duplicate_count:
        # First sample wins, including runs of more than two equal timestamps.
        keep[1:] = np.asarray([delta != 0 for delta in differences], dtype=bool)
        x = x[keep]
        ts = ts[keep]
        if conf is not None:
            conf = conf[keep]

    n = int(len(ts))
    if n < 2:
        result = _empty_insufficient("fewer than two unique timestamps", original_n)
        result.n_total_frames = original_n
        result.n_valid_frames = n
        result.provenance.update({
            "duplicate_timestamps_dropped": original_n - n,
            "duplicate_timestamp_policy": cfg.duplicate_timestamp_policy.value,
            "confidence_supplied": face_conf is not None,
            "fps_nominal": fps_value,
            "metric_registry_version": cfg.metric_registry_version,
        })
        return result

    x = x.astype(np.float64, copy=False)
    metric_channels = tuple(cfg.blendshape_channels)
    # The v0.2 metrics operate on channels 0..51 only. Other channel values are
    # inspected solely to preserve their per-channel status below.
    metric_values = x[:, metric_channels]
    frame_valid = np.all(np.isfinite(metric_values), axis=1)
    in_range = np.all(
        (metric_values >= -cfg.range_tolerance)
        & (metric_values <= 1.0 + cfg.range_tolerance),
        axis=1,
    )
    frame_valid &= in_range
    if conf is not None and cfg.face_conf_threshold is not None:
        frame_valid &= conf >= cfg.face_conf_threshold

    differences = _python_differences_ns(ts)
    max_gap_ns = int(cfg.max_gap_ms * 1_000_000)
    gaps = [delta > max_gap_ns for delta in differences]
    connected = [not gap for gap in gaps]
    total_support_ns = sum(delta for delta, is_connected in zip(differences, connected) if is_connected)
    valid_support_ns = sum(
        delta
        for i, (delta, is_connected) in enumerate(zip(differences, connected))
        if is_connected and frame_valid[i] and frame_valid[i + 1]
    )
    n_valid = int(frame_valid.sum())
    frame_fraction = n_valid / n
    consecutive_invalid_ns = _longest_invalid_run_ns(differences, gaps, frame_valid)

    # Segment intervals are half-open frame-index ranges. No interval from a gap is
    # included in either support total.
    boundaries = [0] + [i + 1 for i, is_gap in enumerate(gaps) if is_gap] + [n]
    segments = [(int(start), int(end)) for start, end in zip(boundaries[:-1], boundaries[1:]) if end > start]

    total_support_s = total_support_ns / 1e9
    valid_support_s = valid_support_ns / 1e9
    min_temporal_support_ns = int(cfg.min_valid_duration_s * 1_000_000_000)
    insufficient_reason = None
    if n_valid < 2 or total_support_ns == 0:
        insufficient_reason = "insufficient temporal support"
    elif frame_fraction < cfg.min_valid_frame_fraction:
        insufficient_reason = "valid frame fraction below configured minimum"
    elif valid_support_ns < min_temporal_support_ns:
        insufficient_reason = "valid temporal support below configured minimum"

    status = StreamStatus.INSUFFICIENT_STREAM if insufficient_reason else StreamStatus.VALID_STREAM
    channel_statuses: list[ChannelStatus] = []
    channel_reasons: list[str | None] = []
    not_measured = availability.not_measured_channels
    measured = availability.measured_channels
    for channel in range(FACE_TOKEN_CHANNELS):
        if channel in not_measured:
            channel_statuses.append(ChannelStatus.NOT_MEASURED)
            channel_reasons.append(availability.reasons.get(channel, "not measured by producer"))
            continue
        values = x[:, channel]
        channel_invalid = not np.all(np.isfinite(values))
        if channel < METRIC_CHANNELS:
            channel_invalid |= bool(np.any(
                (values < -cfg.range_tolerance) | (values > 1.0 + cfg.range_tolerance)
            ))
        if channel_invalid:
            channel_statuses.append(ChannelStatus.CHANNEL_INVALID)
            channel_reasons.append("non-finite or out-of-range channel values")
        elif status is StreamStatus.INSUFFICIENT_STREAM:
            channel_statuses.append(ChannelStatus.CHANNEL_INSUFFICIENT)
            channel_reasons.append(insufficient_reason)
        else:
            channel_statuses.append(ChannelStatus.MEASURED)
            channel_reasons.append(None)

    return MeasurementResult(
        stream_status=status,
        stream_reason=insufficient_reason,
        n_valid_frames=n_valid,
        n_total_frames=original_n,
        valid_frame_fraction=float(frame_fraction),
        consecutive_invalid_duration_s=consecutive_invalid_ns / 1e9,
        channel_statuses=tuple(channel_statuses),
        channel_reasons=tuple(channel_reasons),
        segments=segments,
        provenance={
            "fps_nominal": fps_value,
            "confidence_supplied": face_conf is not None,
            "duplicate_timestamps_dropped": original_n - n,
            "duplicate_timestamp_policy": cfg.duplicate_timestamp_policy.value,
            "metric_registry_version": cfg.metric_registry_version,
            "total_temporal_support_s": total_support_s,
            "valid_temporal_support_s": valid_support_s,
        },
        total_temporal_support_s=total_support_s,
        valid_temporal_support_s=valid_support_s,
    )
