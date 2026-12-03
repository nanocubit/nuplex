from __future__ import annotations

import numpy as np
import pytest

from eval.measurement.metrics import measure_stream
from eval.measurement.types import (
    ChannelAvailability,
    DuplicateTimestampPolicy,
    MeasurementConfig,
    StreamStatus,
)


def availability():
    return ChannelAvailability(frozenset(range(63)), frozenset())


def stream(count: int, period_ns: int = 40_000_000):
    x = np.full((count, 63), 0.25, dtype=np.float64)
    ts = np.arange(count, dtype=np.int64) * period_ns
    return x, ts


def cfg(**kwargs):
    base = dict(
        min_valid_duration_s=0.1,
        window_s=2.0,
        hop_s=2.0,
        min_window_valid_frames=2,
        min_window_valid_fraction=0.5,
        min_window_temporal_coverage_fraction=0.5,
    )
    base.update(kwargs)
    return MeasurementConfig(**base)


def test_exact_two_second_25fps_clip_forms_one_measured_window():
    x, ts = stream(50)
    result = measure_stream(x, ts, 25.0, availability(), config=cfg())
    assert result.stream_status is StreamStatus.VALID_STREAM
    assert result.provenance["n_windows_total"] == 1
    assert result.provenance["n_windows_measured"] == 1
    assert result.windows[0]["start_ns"] == 0
    assert result.windows[0]["end_ns"] == 2_000_000_000
    assert result.windows[0]["n_frames"] == 50


def test_partial_last_window_does_not_extrapolate_or_fake_coverage():
    x, ts = stream(55)
    result = measure_stream(x, ts, 25.0, availability(), config=cfg(window_s=1.0, hop_s=0.75))
    assert result.windows[-1]["start_ns"] == 3_000_000_000
    assert result.windows[-1]["valid_temporal_coverage_fraction"] < 0.5
    assert result.windows[-1]["status"] == "INSUFFICIENT_WINDOW"


def test_half_open_frame_boundaries_place_right_edge_in_next_window():
    x, ts = stream(51)
    result = measure_stream(x, ts, 25.0, availability(), config=cfg(window_s=1.0, hop_s=1.0))
    assert result.windows[0]["n_frames"] == 25
    assert result.windows[1]["n_frames"] == 25
    assert result.windows[1]["start_ns"] == 1_000_000_000


def test_gap_at_window_boundary_does_not_make_either_adjacent_window_cross_gap():
    x, ts = stream(76)
    ts[25:] += 500_000_000
    result = measure_stream(x, ts, 25.0, availability(), config=cfg(window_s=1.0, hop_s=1.0))
    first = result.windows[0]
    second = next(w for w in result.windows if w["start_ns"] == 1_000_000_000)
    assert first["status"] == "MEASURED"
    assert second["status"] == "INSUFFICIENT_WINDOW"
    assert "gap" in second["reason"]


def test_window_crossing_gap_is_insufficient_and_keeps_segments_separate():
    x, ts = stream(100)
    ts[50:] += 600_000_000
    result = measure_stream(x, ts, 25.0, availability(), config=cfg(window_s=2.0, hop_s=2.0))
    assert result.windows[0]["status"] == "INSUFFICIENT_WINDOW"
    assert len(result.windows[0]["valid_segments"]) >= 2
    assert result.windows[0]["metrics"] is None


def test_invalid_frame_between_valid_frames_does_not_create_velocity_bridge():
    x, ts = stream(50)
    x[20, 0] = np.nan
    result = measure_stream(x, ts, 25.0, availability(), config=cfg())
    assert result.windows[0]["status"] == "MEASURED"
    # A local gap in validity is reflected by a split in valid temporal support.
    segments = result.windows[0]["valid_segments"]
    assert len(segments) >= 2


def test_duplicate_keep_first_keeps_face_confidence_aligned():
    x, ts = stream(51)
    ts[10] = ts[9]
    conf = np.ones(51, dtype=np.float64)
    conf[9] = 0.1
    conf[10] = 1.0
    result = measure_stream(
        x, ts, 25.0, availability(), face_conf=conf,
        config=cfg(duplicate_timestamp_policy=DuplicateTimestampPolicy.KEEP_FIRST),
    )
    assert result.provenance["duplicate_timestamps_dropped"] == 1
    assert result.provenance["confidence_supplied"] is True
    assert result.stream_status is StreamStatus.VALID_STREAM
    assert result.n_valid_frames == 49


def test_no_measured_windows_returns_none_metrics_not_zeroes():
    x, ts = stream(50)
    result = measure_stream(
        x, ts, 25.0, availability(),
        config=cfg(min_window_valid_fraction=1.0, min_window_temporal_coverage_fraction=1.0,
                   min_window_valid_frames=51),
    )
    assert result.provenance["n_windows_measured"] == 0
    assert result.metrics is None
    assert result.windows[0]["status"] == "INSUFFICIENT_WINDOW"


def test_invalid_or_insufficient_stream_short_circuits_windows():
    x, ts = stream(50)
    ts[2] = ts[1]
    result = measure_stream(x, ts, 25.0, availability(), config=cfg())
    assert result.stream_status is StreamStatus.INVALID_STREAM
    assert result.windows == []
    assert result.provenance["n_windows_total"] == 0
