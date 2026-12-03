import numpy as np
import pytest

from eval.measurement.metrics import measure_stream
from eval.measurement.types import ChannelAvailability, DuplicateTimestampPolicy, MeasurementConfig, StreamStatus


def avail():
    return ChannelAvailability(frozenset(range(63)), frozenset())


def cfg(**kwargs):
    defaults = dict(min_valid_duration_s=0.1, window_s=2.0, hop_s=2.0,
                    min_window_valid_frames=2, min_window_valid_fraction=0.5,
                    min_window_temporal_coverage_fraction=0.5)
    defaults.update(kwargs)
    return MeasurementConfig(**defaults)


def make(n, step=40_000_000):
    return np.full((n,63), .2), np.arange(n,dtype=np.int64)*step


def test_exact_two_second_25fps_clip():
    x,t=make(50)
    r=measure_stream(x,t,25,avail(),config=cfg())
    assert r.provenance["n_windows_total"] == 1
    assert r.windows[0]["n_frames"] == 50
    assert r.windows[0]["end_ns"] == 2_000_000_000


def test_half_open_boundary_right_frame_goes_in_next_window():
    x,t=make(51)
    r=measure_stream(x,t,25,avail(),config=cfg(window_s=1,hop_s=1))
    assert r.windows[0]["n_frames"] == 25
    assert r.windows[1]["n_frames"] == 25
    assert r.windows[1]["start_ns"] == 1_000_000_000


def test_partial_last_window_support_limited_to_nominal_tail():
    x,t=make(55)
    r=measure_stream(x,t,25,avail(),config=cfg(window_s=1,hop_s=.75))
    last=r.windows[-1]
    assert last["start_ns"] == 3_000_000_000
    assert last["valid_temporal_coverage_fraction"] < .5
    assert last["status"] == "INSUFFICIENT_WINDOW"


def test_gap_inside_window_is_explicitly_insufficient():
    x,t=make(100)
    t[50:]+=600_000_000
    r=measure_stream(x,t,25,avail(),config=cfg())
    assert r.windows[0]["status"] == "INSUFFICIENT_WINDOW"
    assert len(r.windows[0]["valid_segments"]) >= 2


def test_gap_on_window_boundary_is_not_misclassified_as_crossing_left_window():
    x,t=make(76)
    t[25:]+=500_000_000
    r=measure_stream(x,t,25,avail(),config=cfg(window_s=1,hop_s=1))
    assert r.windows[0]["status"] == "MEASURED"
    assert next(w for w in r.windows if w["start_ns"]==1_000_000_000)["status"] == "INSUFFICIENT_WINDOW"


def test_invalid_frame_splits_valid_support_and_velocity_pairs():
    x,t=make(50)
    x[20,0]=np.nan
    r=measure_stream(x,t,25,avail(),config=cfg())
    assert r.windows[0]["status"] == "MEASURED"
    assert len(r.windows[0]["valid_segments"]) == 2


def test_duplicates_keep_confidence_aligned():
    x,t=make(51)
    t[10]=t[9]
    conf=np.ones(51); conf[9]=.1; conf[10]=1
    r=measure_stream(x,t,25,avail(),face_conf=conf,
       config=cfg(duplicate_timestamp_policy=DuplicateTimestampPolicy.KEEP_FIRST))
    assert r.provenance["duplicate_timestamps_dropped"] == 1
    assert r.n_valid_frames == 49


def test_no_measured_windows_keeps_metrics_none():
    x,t=make(50)
    r=measure_stream(x,t,25,avail(),config=cfg(min_window_valid_frames=51))
    assert r.provenance["n_windows_measured"] == 0
    assert r.metrics is None
    assert r.windows[0]["status"] == "INSUFFICIENT_WINDOW"


def test_invalid_stream_short_circuits_windows():
    x,t=make(50); t[2]=t[1]
    r=measure_stream(x,t,25,avail(),config=cfg())
    assert r.stream_status is StreamStatus.INVALID_STREAM
    assert r.windows == []
