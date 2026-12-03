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


def _result(status: StreamStatus, reason: str | None, original_n: int) -> MeasurementResult:
    channel_status = ChannelStatus.CHANNEL_INVALID if status is StreamStatus.INVALID_STREAM else ChannelStatus.CHANNEL_INSUFFICIENT
    return MeasurementResult(
        stream_status=status,
        stream_reason=reason,
        n_valid_frames=0,
        n_total_frames=original_n,
        valid_frame_fraction=0.0,
        consecutive_invalid_duration_s=0.0,
        channel_statuses=tuple(channel_status for _ in range(FACE_TOKEN_CHANNELS)),
        channel_reasons=tuple(reason for _ in range(FACE_TOKEN_CHANNELS)),
    )


def _timestamp_deltas(ts: np.ndarray) -> list[int]:
    return [int(b) - int(a) for a, b in zip(ts[:-1], ts[1:])]


def validate_stream(
    face_tokens: ArrayLike,
    timestamps_ns: ArrayLike,
    fps: float,
    availability: ChannelAvailability,
    face_conf: ArrayLike | None = None,
    config: MeasurementConfig | None = None,
) -> MeasurementResult:
    cfg = config or MeasurementConfig()
    try:
        x, ts = np.asarray(face_tokens), np.asarray(timestamps_ns)
    except (TypeError, ValueError) as exc:
        return _result(StreamStatus.INVALID_STREAM, f"invalid array input: {exc}", 0)
    n0 = int(x.shape[0]) if x.ndim else 0
    if x.ndim != 2 or x.shape[1] != FACE_TOKEN_CHANNELS:
        return _result(StreamStatus.INVALID_STREAM, "face_tokens must have shape [T,63]", n0)
    if x.dtype.kind not in "iuf":
        return _result(StreamStatus.INVALID_STREAM, "face_tokens must have a real numeric dtype", n0)
    if ts.ndim != 1 or ts.shape != (n0,) or ts.dtype.kind != "i":
        return _result(StreamStatus.INVALID_STREAM, "timestamps_ns must be signed integer [T]", n0)
    try:
        fps_value = float(fps)
    except (TypeError, ValueError, OverflowError):
        return _result(StreamStatus.INVALID_STREAM, "fps must be finite and positive", n0)
    if not math.isfinite(fps_value) or fps_value <= 0:
        return _result(StreamStatus.INVALID_STREAM, "fps must be finite and positive", n0)
    if not isinstance(availability, ChannelAvailability):
        return _result(StreamStatus.INVALID_STREAM, "availability must be ChannelAvailability", n0)
    try:
        availability.validate(FACE_TOKEN_CHANNELS)
    except (ValueError, TypeError, AttributeError) as exc:
        return _result(StreamStatus.INVALID_STREAM, f"invalid availability: {exc}", n0)

    conf = None
    if face_conf is not None:
        try:
            conf = np.asarray(face_conf)
        except (TypeError, ValueError) as exc:
            return _result(StreamStatus.INVALID_STREAM, f"invalid face_conf: {exc}", n0)
        if conf.ndim != 1 or conf.shape != (n0,) or conf.dtype.kind not in "iuf":
            return _result(StreamStatus.INVALID_STREAM, "face_conf must be real numeric [T]", n0)
        conf = conf.astype(np.float64, copy=False)
        if not np.all(np.isfinite(conf)) or np.any((conf < 0) | (conf > 1)):
            return _result(StreamStatus.INVALID_STREAM, "face_conf must be finite and in [0,1]", n0)

    if n0 == 0:
        result = _result(StreamStatus.INSUFFICIENT_STREAM, "empty stream", 0)
        result.provenance = {"fps_nominal": fps_value, "confidence_supplied": conf is not None,
                             "duplicate_timestamps_dropped": 0}
        return result
    ts = ts.astype(np.int64, copy=False)
    deltas = _timestamp_deltas(ts)
    if any(d < 0 for d in deltas):
        return _result(StreamStatus.INVALID_STREAM, "timestamps must be monotonically non-decreasing", n0)
    duplicates = sum(d == 0 for d in deltas)
    if duplicates and cfg.duplicate_timestamp_policy is DuplicateTimestampPolicy.REJECT:
        return _result(StreamStatus.INVALID_STREAM, "duplicate timestamps rejected by policy", n0)
    keep = np.ones(n0, dtype=bool)
    if duplicates:
        keep[1:] = np.asarray([d != 0 for d in deltas], dtype=bool)
        x, ts = x[keep], ts[keep]
        if conf is not None:
            conf = conf[keep]
    n = len(ts)
    if n < 2:
        result = _result(StreamStatus.INSUFFICIENT_STREAM, "fewer than two unique timestamps", n0)
        result.n_total_frames = n0
        result.n_valid_frames = n
        result.provenance = {"fps_nominal": fps_value, "confidence_supplied": face_conf is not None,
                             "duplicate_timestamps_dropped": n0 - n}
        return result

    values = x[:, :METRIC_CHANNELS].astype(np.float64, copy=False)
    frame_valid = np.all(np.isfinite(values), axis=1)
    frame_valid &= np.all((values >= -cfg.range_tolerance) & (values <= 1 + cfg.range_tolerance), axis=1)
    if conf is not None and cfg.face_conf_threshold is not None:
        frame_valid &= conf >= cfg.face_conf_threshold
    deltas = _timestamp_deltas(ts)
    max_gap_ns = int(cfg.max_gap_ms * 1_000_000)
    gaps = [delta > max_gap_ns for delta in deltas]

    support = 0
    valid_support = 0
    for i, delta in enumerate(deltas):
        if not gaps[i]:
            support += delta
            if frame_valid[i] and frame_valid[i + 1]:
                valid_support += delta
    nominal_ns = int(round(1_000_000_000 / fps_value))
    tail_support = min(nominal_ns, max_gap_ns)
    support += tail_support
    if frame_valid[-1]:
        valid_support += tail_support

    longest_invalid = 0
    run = 0
    for i, delta in enumerate(deltas):
        if gaps[i]:
            longest_invalid = max(longest_invalid, run)
            run = 0
        elif not frame_valid[i] or not frame_valid[i + 1]:
            run += delta
        else:
            longest_invalid = max(longest_invalid, run)
            run = 0
    longest_invalid = max(longest_invalid, run)
    n_valid = int(frame_valid.sum())
    fraction = n_valid / n
    reason = None
    status = StreamStatus.VALID_STREAM
    if n_valid < 2 or support <= 0 or valid_support < int(cfg.min_valid_duration_s * 1e9):
        status, reason = StreamStatus.INSUFFICIENT_STREAM, "insufficient valid temporal support"
    elif fraction < cfg.min_valid_frame_fraction:
        status, reason = StreamStatus.INSUFFICIENT_STREAM, "valid frame fraction below configured minimum"

    channel_statuses, channel_reasons = [], []
    for c in range(FACE_TOKEN_CHANNELS):
        if c in availability.not_measured_channels:
            channel_statuses.append(ChannelStatus.NOT_MEASURED)
            channel_reasons.append(availability.reasons.get(c, "not measured by producer"))
        elif c < METRIC_CHANNELS and not np.all(np.isfinite(x[:, c])):
            channel_statuses.append(ChannelStatus.CHANNEL_INVALID)
            channel_reasons.append("non-finite values")
        elif status is StreamStatus.INSUFFICIENT_STREAM:
            channel_statuses.append(ChannelStatus.CHANNEL_INSUFFICIENT)
            channel_reasons.append(reason)
        else:
            channel_statuses.append(ChannelStatus.MEASURED)
            channel_reasons.append(None)
    boundaries = [0] + [i + 1 for i, gap in enumerate(gaps) if gap] + [n]
    segments = [(a, b) for a, b in zip(boundaries[:-1], boundaries[1:]) if b > a]
    return MeasurementResult(
        stream_status=status,
        stream_reason=reason,
        n_valid_frames=n_valid,
        n_total_frames=n0,
        valid_frame_fraction=float(fraction),
        consecutive_invalid_duration_s=longest_invalid / 1e9,
        channel_statuses=tuple(channel_statuses),
        channel_reasons=tuple(channel_reasons),
        segments=segments,
        provenance={"fps_nominal": fps_value, "confidence_supplied": face_conf is not None,
                    "duplicate_timestamps_dropped": n0 - n,
                    "duplicate_timestamp_policy": cfg.duplicate_timestamp_policy.value},
        total_temporal_support_s=support / 1e9,
        valid_temporal_support_s=valid_support / 1e9,
    )
