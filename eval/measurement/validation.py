from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .types import (
    ChannelAvailability,
    ChannelStatus,
    DuplicateTimestampPolicy,
    MeasurementConfig,
    MeasurementResult,
    StreamStatus,
)


def _invalid_result(reason: str, n: int, n_channels: int) -> MeasurementResult:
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


def _insufficient_result(reason: str, n: int, original_n: int, n_channels: int) -> MeasurementResult:
    return MeasurementResult(
        stream_status=StreamStatus.INSUFFICIENT_STREAM,
        stream_reason=reason,
        n_valid_frames=n,
        n_total_frames=original_n,
        valid_frame_fraction=0.0,
        consecutive_invalid_duration_s=0.0,
        channel_statuses=tuple(
            ChannelStatus.CHANNEL_INSUFFICIENT for _ in range(n_channels)
        ),
        channel_reasons=tuple(reason for _ in range(n_channels)),
    )


def _longest_invalid_run_duration_ns(timestamps: np.ndarray, valid: np.ndarray) -> int:
    if len(valid) == 0:
        return 0
    best = 0
    start = None
    for i, ok in enumerate(valid):
        if not ok and start is None:
            start = i
        if ok and start is not None:
            end_time = int(timestamps[i - 1])
            best = max(best, end_time - int(timestamps[start]))
            start = None
    if start is not None:
        best = max(best, int(timestamps[-1]) - int(timestamps[start]))
    return best


def validate_stream(
    face_tokens: ArrayLike,
    timestamps_ns: ArrayLike,
    fps: float,
    availability: ChannelAvailability,
    face_conf: ArrayLike | None = None,
    config: MeasurementConfig | None = None,
) -> MeasurementResult:
    cfg = config or MeasurementConfig()
    x = np.asarray(face_tokens)
    ts = np.asarray(timestamps_ns)
    if x.ndim != 2 or x.shape[1] != cfg.expected_channels:
        return _invalid_result(
            f"face_tokens must have shape [T,{cfg.expected_channels}]",
            len(x) if x.ndim else 0,
            cfg.expected_channels,
        )
    original_n = x.shape[0]
    if ts.ndim != 1 or len(ts) != original_n or not np.issubdtype(ts.dtype, np.integer):
        return _invalid_result("timestamps_ns must be int array with shape [T]", original_n, cfg.expected_channels)
    if not np.isfinite(fps) or fps <= 0:
        return _invalid_result("fps must be finite and positive", original_n, cfg.expected_channels)
    try:
        availability.validate(cfg.expected_channels)
    except ValueError as exc:
        return _invalid_result(str(exc), original_n, cfg.expected_channels)
    if original_n < 2:
        return _insufficient_result("fewer than two frames", original_n, original_n, cfg.expected_channels)

    ts = ts.astype(np.int64, copy=False)
    differences = np.diff(ts)
    if np.any(differences < 0):
        return _invalid_result(
            "timestamps must be monotonic; out-of-order frame found", original_n, cfg.expected_channels
        )
    duplicate_mask = differences == 0
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count and cfg.duplicate_timestamp_policy is DuplicateTimestampPolicy.REJECT:
        return _invalid_result("duplicate timestamps are rejected by policy", original_n, cfg.expected_channels)

    keep = np.ones(original_n, dtype=bool)
    if duplicate_count:
        keep[1:] = differences != 0
        x = x[keep]
        ts = ts[keep]
    x = x.astype(np.float64, copy=False)
    n = len(x)
    if n < 2:
        return _insufficient_result(
            "fewer than two unique timestamps", n, original_n, cfg.expected_channels
        )

    # Only declared metric channels participate in frame-value validation. Channels 52..62
    # retain their unknown producer semantics and are not used by v0.2 metrics.
    metric_values = x[:, cfg.blendshape_channels]
    frame_valid = np.all(np.isfinite(metric_values), axis=1)
    if face_conf is not None:
        conf = np.asarray(face_conf, dtype=np.float64)
        if conf.ndim != 1 or len(conf) != original_n:
            return _invalid_result("face_conf must have shape [original T]", original_n, cfg.expected_channels)
        conf = conf[keep]
        conf_ok = np.isfinite(conf) & (conf >= 0.0) & (conf <= 1.0)
        if cfg.face_conf_threshold is not None:
            conf_ok &= conf >= cfg.face_conf_threshold
        frame_valid &= conf_ok

    in_range = np.all(
        (metric_values >= -cfg.range_tolerance)
        & (metric_values <= 1.0 + cfg.range_tolerance),
        axis=1,
    )
    frame_valid &= in_range

    gaps = np.diff(ts) > int(cfg.max_gap_ms * 1_000_000)
    n_valid = int(frame_valid.sum())
    fraction = n_valid / max(1, n)
    duration_ns = _longest_invalid_run_duration_ns(ts, frame_valid)
    min_frames = int(np.ceil(cfg.min_valid_duration_s * fps))
    status = StreamStatus.VALID_STREAM
    reason = None
    if fraction < cfg.min_valid_frame_fraction:
        status, reason = StreamStatus.INSUFFICIENT_STREAM, "valid frame fraction below configured minimum"
    elif n_valid < min_frames:
        status, reason = StreamStatus.INSUFFICIENT_STREAM, "valid frame count below duration-derived minimum"
    elif duration_ns > int(cfg.max_gap_ms * 1_000_000):
        status, reason = StreamStatus.INSUFFICIENT_STREAM, "consecutive invalid duration exceeds max gap"

    channel_statuses = []
    channel_reasons = []
    for channel in range(cfg.expected_channels):
        if channel in availability.not_measured_channels:
            channel_statuses.append(ChannelStatus.NOT_MEASURED)
            channel_reasons.append(availability.reasons.get(channel, "not measured by producer"))
        elif channel < 52 and not np.all(np.isfinite(x[:, channel])):
            channel_statuses.append(ChannelStatus.CHANNEL_INVALID)
            channel_reasons.append("non-finite channel values")
        elif status == StreamStatus.INSUFFICIENT_STREAM:
            channel_statuses.append(ChannelStatus.CHANNEL_INSUFFICIENT)
            channel_reasons.append(reason)
        else:
            channel_statuses.append(ChannelStatus.MEASURED)
            channel_reasons.append(None)

    boundaries = [0] + (np.where(gaps)[0] + 1).tolist() + [n]
    segments = [(int(a), int(b)) for a, b in zip(boundaries[:-1], boundaries[1:]) if b > a]
    return MeasurementResult(
        stream_status=status,
        stream_reason=reason,
        n_valid_frames=n_valid,
        n_total_frames=original_n,
        valid_frame_fraction=float(fraction),
        consecutive_invalid_duration_s=duration_ns / 1e9,
        channel_statuses=tuple(channel_statuses),
        channel_reasons=tuple(channel_reasons),
        segments=segments,
        provenance={
            "fps_nominal": float(fps),
            "confidence_supplied": face_conf is not None,
            "duplicate_timestamps_dropped": original_n - n,
            "duplicate_timestamp_policy": cfg.duplicate_timestamp_policy.value,
            "metric_registry_version": cfg.metric_registry_version,
        },
    )
