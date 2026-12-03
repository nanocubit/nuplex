from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .registry import METRIC_REGISTRY_SHA256
from .types import (
    FACE_TOKEN_CHANNELS, METRIC_CHANNELS, ChannelAvailability, MeasurementConfig,
    MeasurementResult, StreamStatus,
)
from .validation import validate_stream

IMPLEMENTED_METRICS = {"std", "range", "vel"}


def compute_window_metrics(face_tokens: ArrayLike, timestamps_ns: ArrayLike,
                           valid_mask: ArrayLike, config: MeasurementConfig | None = None) -> dict[str, np.ndarray]:
    cfg = config or MeasurementConfig()
    x, ts, valid = np.asarray(face_tokens), np.asarray(timestamps_ns), np.asarray(valid_mask)
    if x.ndim != 2 or x.shape[1] != FACE_TOKEN_CHANNELS or x.dtype.kind not in "iuf":
        raise ValueError("face_tokens must be real numeric [T,63]")
    if ts.shape != (len(x),) or ts.dtype.kind != "i":
        raise ValueError("timestamps_ns must be signed integer [T]")
    if valid.shape != (len(x),) or valid.dtype.kind != "b":
        raise ValueError("valid_mask must be boolean [T]")
    deltas = [int(b) - int(a) for a, b in zip(ts[:-1], ts[1:])]
    if any(d < 0 for d in deltas):
        raise ValueError("timestamps must be monotonically non-decreasing")
    values = x[:, :METRIC_CHANNELS].astype(np.float64, copy=False)
    selected = values[valid]
    if len(selected) < 2:
        raise ValueError("at least two valid frames required")
    if not np.all(np.isfinite(selected)) or np.any((selected < -cfg.range_tolerance) | (selected > 1 + cfg.range_tolerance)):
        raise ValueError("valid metric values must be finite and within configured range")
    std = np.std(selected, axis=0, ddof=0, dtype=np.float64)
    low = np.quantile(selected, cfg.range_low_quantile, axis=0, method="linear")
    high = np.quantile(selected, cfg.range_high_quantile, axis=0, method="linear")
    robust_range = high - low
    eligible = [(i, d / 1e9) for i, d in enumerate(deltas)
                if valid[i] and valid[i + 1] and 0 < d <= cfg.max_gap_ms * 1e6]
    if not eligible:
        raise ValueError("velocity has no adjacent valid pairs within max_gap_ms")
    vel = np.stack([(values[i + 1] - values[i]) / dt for i, dt in eligible])
    return {"std": std, "range": robust_range, "vel": np.sqrt(np.mean(vel * vel, axis=0, dtype=np.float64))}


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _window_segments(ts: list[int], valid: np.ndarray, nominal_ns: int, max_gap_ns: int):
    total: list[tuple[int, int]] = []
    valid_intervals: list[tuple[int, int]] = []
    gap_intervals: list[tuple[int, int]] = []
    for i in range(len(ts) - 1):
        a, b = ts[i], ts[i + 1]
        gap = b - a > max_gap_ns
        support_end = min(b, a + nominal_ns) if gap else b
        if support_end > a:
            total.append((a, support_end))
            if valid[i] and (gap or valid[i + 1]):
                valid_intervals.append((a, support_end))
        if gap:
            gap_intervals.append((a, b))
    tail_end = ts[-1] + min(nominal_ns, max_gap_ns)
    if tail_end > ts[-1]:
        total.append((ts[-1], tail_end))
        if valid[-1]:
            valid_intervals.append((ts[-1], tail_end))
    return _merge(total), _merge(valid_intervals), gap_intervals, max((b for _, b in total), default=ts[-1])


def _build_windows(x: np.ndarray, ts: np.ndarray, valid: np.ndarray, fps: float,
                   cfg: MeasurementConfig) -> list[dict[str, Any]]:
    if len(ts) == 0:
        return []
    window_ns, hop_ns = round(cfg.window_s * 1e9), round(cfg.hop_s * 1e9)
    nominal_ns = max(1, round(1e9 / fps))
    max_gap_ns = int(cfg.max_gap_ms * 1e6)
    times = [int(t) for t in ts]
    total_intervals, valid_intervals, gap_intervals, stream_end = _window_segments(times, valid, nominal_ns, max_gap_ns)
    windows = []
    start = times[0]
    while start < stream_end:
        end = start + window_ns
        indices = [i for i, t in enumerate(times) if start <= t < end]
        n_valid = sum(bool(valid[i]) for i in indices)
        frac = n_valid / len(indices) if indices else 0.0
        def clipped(intervals):
            return _merge([(max(start, a), min(end, b)) for a, b in intervals if max(start, a) < min(end, b)])
        total = clipped(total_intervals)
        vsegments = clipped(valid_intervals)
        total_ns = sum(b-a for a,b in total)
        valid_ns = sum(b-a for a,b in vsegments)
        coverage = min(1.0, valid_ns / window_ns)
        crosses_gap = any(start < b and end > a for a,b in gap_intervals)
        reason = None
        metrics = None
        status = "MEASURED"
        if crosses_gap:
            status, reason = "INSUFFICIENT_WINDOW", "window intersects temporal gap"
        elif len(indices) < cfg.min_window_valid_frames:
            status, reason = "INSUFFICIENT_WINDOW", "too few frames"
        elif frac < cfg.min_window_valid_fraction:
            status, reason = "INSUFFICIENT_WINDOW", "valid frame fraction below minimum"
        elif coverage < cfg.min_window_temporal_coverage_fraction:
            status, reason = "INSUFFICIENT_WINDOW", "valid temporal coverage below minimum"
        else:
            ix = np.asarray(indices, dtype=np.intp)
            try:
                metrics = compute_window_metrics(x[ix], ts[ix], valid[ix], cfg)
            except ValueError as exc:
                status, reason = "INSUFFICIENT_WINDOW", str(exc)
        windows.append({"start_ns": start, "end_ns": end, "n_frames": len(indices),
                        "n_valid_frames": n_valid, "valid_frame_fraction": float(frac),
                        "valid_temporal_coverage_fraction": float(coverage),
                        "valid_segments": vsegments, "total_temporal_support_ns": total_ns,
                        "valid_temporal_support_ns": valid_ns, "status": status,
                        "reason": reason, "metrics": metrics})
        start += hop_ns
    return windows


def measure_stream(face_tokens: ArrayLike, timestamps_ns: ArrayLike, fps: float,
                   availability: ChannelAvailability, face_conf: ArrayLike | None = None,
                   config: MeasurementConfig | None = None) -> MeasurementResult:
    cfg = config or MeasurementConfig()
    x, ts = np.asarray(face_tokens), np.asarray(timestamps_ns)
    result = validate_stream(x, ts, fps, availability, face_conf, cfg)
    result.provenance.update({"fps_nominal": float(fps), "confidence_supplied": face_conf is not None,
        "duplicate_timestamp_policy": cfg.duplicate_timestamp_policy.value,
        "duplicate_timestamps_dropped": result.provenance.get("duplicate_timestamps_dropped", 0),
        "max_gap_ns": int(cfg.max_gap_ms * 1e6), "metric_registry_version": cfg.metric_registry_version,
        "metric_registry_sha256": METRIC_REGISTRY_SHA256, "metric_names": sorted(IMPLEMENTED_METRICS),
        "n_windows_total": 0, "n_windows_measured": 0})
    if result.stream_status is not StreamStatus.VALID_STREAM:
        result.metrics, result.windows = None, []
        return result
    keep = np.ones(len(ts), dtype=bool)
    if cfg.duplicate_timestamp_policy.value == "keep_first":
        keep[1:] = np.asarray([int(b) != int(a) for a,b in zip(ts[:-1], ts[1:])], dtype=bool)
    x, ts = x[keep], ts[keep]
    conf = None if face_conf is None else np.asarray(face_conf)[keep]
    metric_values = x[:, cfg.blendshape_channels].astype(np.float64, copy=False)
    valid = np.all(np.isfinite(metric_values), axis=1)
    valid &= np.all((metric_values >= -cfg.range_tolerance) & (metric_values <= 1+cfg.range_tolerance), axis=1)
    if conf is not None and cfg.face_conf_threshold is not None:
        valid &= np.asarray(conf, dtype=np.float64) >= cfg.face_conf_threshold
    windows = _build_windows(x, ts, valid, float(fps), cfg)
    measured = [w for w in windows if w["status"] == "MEASURED"]
    result.windows = windows
    result.metrics = ({name: np.stack([w["metrics"][name] for w in measured])
                       for name in sorted(IMPLEMENTED_METRICS)} if measured else None)
    result.provenance.update({"n_windows_total": len(windows), "n_windows_measured": len(measured)})
    return result


def measure_windows(face_tokens: ArrayLike, timestamps_ns: ArrayLike, valid_mask: ArrayLike,
                    config: MeasurementConfig | None = None) -> list[dict[str, Any]]:
    cfg = config or MeasurementConfig()
    return _build_windows(np.asarray(face_tokens), np.asarray(timestamps_ns), np.asarray(valid_mask), 25.0, cfg)
