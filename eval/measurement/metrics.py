from __future__ import annotations
import numpy as np
from .types import MeasurementConfig, MeasurementResult, StreamStatus, ChannelStatus

IMPLEMENTED_METRICS = {"std", "range", "vel"}

def compute_window_metrics(
    face_tokens: np.ndarray,
    timestamps_ns: np.ndarray,
    valid_mask: np.ndarray,
    config: MeasurementConfig | None = None,
) -> dict[str, np.ndarray]:
    """Compute only source-verified blendshape metrics (channels 0..51)."""
    cfg = config or MeasurementConfig()
    x = np.asarray(face_tokens, dtype=np.float64)
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    valid = np.asarray(valid_mask, dtype=bool)
    if x.ndim != 2 or x.shape[1] != cfg.expected_channels:
        raise ValueError("face_tokens must be [T,63]")
    if ts.shape != (len(x),) or valid.shape != (len(x),):
        raise ValueError("timestamps and valid_mask must have shape [T]")
    idx = np.asarray(cfg.blendshape_channels, dtype=int)
    if len(idx) == 0:
        raise ValueError("no verified channels configured")
    xv, tv = x[valid][:, idx], ts[valid]
    if len(xv) < 2:
        raise ValueError("at least two valid frames required")
    dt = np.diff(tv).astype(np.float64) / 1e9
    if np.any(dt <= 0) or np.any(dt > cfg.max_gap_ms / 1000):
        raise ValueError("window contains duplicate, reversed, or over-limit time gap")
    derivative = np.diff(xv, axis=0) / dt[:, None]
    return {
        "std": np.std(xv, axis=0, ddof=0),
        "range": np.percentile(xv, 95, axis=0) - np.percentile(xv, 5, axis=0),
        "vel": np.std(derivative, axis=0, ddof=0),
    }

def measure_windows(
    face_tokens: np.ndarray,
    timestamps_ns: np.ndarray,
    valid_mask: np.ndarray,
    config: MeasurementConfig | None = None,
) -> list[dict]:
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
