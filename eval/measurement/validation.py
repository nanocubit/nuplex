from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike
from .types import (
    ChannelAvailability, ChannelStatus, MeasurementConfig, MeasurementResult, StreamStatus
)

def _invalid_result(reason: str, n: int, n_channels: int) -> MeasurementResult:
    return MeasurementResult(
        stream_status=StreamStatus.INVALID_STREAM, stream_reason=reason,
        n_valid_frames=0, n_total_frames=n, valid_frame_fraction=0.0,
        consecutive_invalid_duration_s=0.0,
        channel_statuses=tuple(ChannelStatus.CHANNEL_INVALID for _ in range(n_channels)),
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
        return _invalid_result(f"face_tokens must have shape [T,{cfg.expected_channels}]", len(x) if x.ndim else 0, cfg.expected_channels)
    n = x.shape[0]
    if ts.ndim != 1 or len(ts) != n or not np.issubdtype(ts.dtype, np.integer):
        return _invalid_result("timestamps_ns must be int array with shape [T]", n, cfg.expected_channels)
    if not np.isfinite(fps) or fps <= 0:
        return _invalid_result("fps must be finite and positive", n, cfg.expected_channels)
    try:
        availability.validate(cfg.expected_channels)
    except ValueError as exc:
        return _invalid_result(str(exc), n, cfg.expected_channels)
    if n < 2:
        return MeasurementResult(
            StreamStatus.INSUFFICIENT_STREAM, "fewer than two frames", n, n, 0.0, 0.0,
            tuple(ChannelStatus.CHANNEL_INSUFFICIENT for _ in range(cfg.expected_channels)),
            tuple("fewer than two frames" for _ in range(cfg.expected_channels)),
        )
    if np.any(np.diff(ts.astype(np.int64)) < 0):
        return _invalid_result("timestamps must be monotonic; out-of-order frame found", n, cfg.expected_channels)

    # Duplicate timestamps: keep the first frame at each timestamp.
    keep = np.ones(n, dtype=bool)
    keep[1:] = np.diff(ts.astype(np.int64)) != 0
    x = x[keep].astype(np.float64, copy=False)
    ts = ts[keep].astype(np.int64, copy=False)
    n = len(x)
    if n < 2:
        return MeasurementResult(
            StreamStatus.INSUFFICIENT_STREAM, "fewer than two unique timestamps", n, len(keep),
            0.0, 0.0, tuple(ChannelStatus.CHANNEL_INSUFFICIENT for _ in range(cfg.expected_channels)),
            tuple("fewer than two unique timestamps" for _ in range(cfg.expected_channels)),
        )

    frame_valid = np.all(np.isfinite(x), axis=1)
    if face_conf is not None:
        conf = np.asarray(face_conf, dtype=np.float64)
        if conf.ndim != 1 or len(conf) != len(keep):
            return _invalid_result("face_conf must have shape [original T]", len(keep), cfg.expected_channels)
        conf = conf[keep]
        conf_ok = np.isfinite(conf) & (conf >= 0.0) & (conf <= 1.0)
        if cfg.face_conf_threshold is not None:
            conf_ok &= conf >= cfg.face_conf_threshold
        frame_valid &= conf_ok

    blend = np.asarray(cfg.blendshape_channels, dtype=int)
    if len(blend):
        vals = x[:, blend]
        in_range = np.all((vals >= -cfg.range_tolerance) & (vals <= 1.0 + cfg.range_tolerance), axis=1)
        frame_valid &= in_range

    # A gap is a segment boundary. It is not treated as an invalid frame.
    gaps = np.diff(ts) > int(cfg.max_gap_ms * 1_000_000)
    n_valid = int(frame_valid.sum())
    fraction = n_valid / max(1, n)
    duration_ns = _longest_invalid_run_duration_ns(ts, frame_valid)
    min_frames = int(np.ceil(cfg.min_valid_duration_s * fps))
    reasons = []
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
    for c in range(cfg.expected_channels):
        if c in availability.not_measured_channels:
            channel_statuses.append(ChannelStatus.NOT_MEASURED)
            channel_reasons.append(availability.reasons.get(c, "not measured by producer"))
        elif not np.all(np.isfinite(x[:, c])):
            channel_statuses.append(ChannelStatus.CHANNEL_INVALID)
            channel_reasons.append("non-finite channel values")
        elif status == StreamStatus.INSUFFICIENT_STREAM:
            channel_statuses.append(ChannelStatus.CHANNEL_INSUFFICIENT)
            channel_reasons.append(reason)
        else:
            channel_statuses.append(ChannelStatus.MEASURED)
            channel_reasons.append(None)

    # Segment intervals are half-open frame-index ranges; gaps split segments.
    boundaries = [0] + (np.where(gaps)[0] + 1).tolist() + [n]
    segments = [(int(a), int(b)) for a, b in zip(boundaries[:-1], boundaries[1:]) if b > a]
    return MeasurementResult(
        stream_status=status, stream_reason=reason, n_valid_frames=n_valid,
        n_total_frames=n, valid_frame_fraction=float(fraction),
        consecutive_invalid_duration_s=duration_ns / 1e9,
        channel_statuses=tuple(channel_statuses), channel_reasons=tuple(channel_reasons),
        segments=segments,
        provenance={"fps_nominal": float(fps), "confidence_supplied": face_conf is not None,
                    "duplicate_timestamps_dropped": int(len(keep) - n)},
    )
