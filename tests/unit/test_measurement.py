import numpy as np
from eval.measurement.types import ChannelAvailability, MeasurementConfig, StreamStatus
from eval.measurement.validation import validate_stream
from eval.measurement.metrics import compute_window_metrics

def availability():
    return ChannelAvailability(
        measured_channels=frozenset(range(63)),
        not_measured_channels=frozenset(),
    )

def test_valid_stream():
    x = np.full((100, 63), 0.2, dtype=np.float32)
    ts = np.arange(100, dtype=np.int64) * 40_000_000
    result = validate_stream(x, ts, 25.0, availability(),
                             np.full(100, 0.9, dtype=np.float32))
    assert result.stream_status == StreamStatus.VALID_STREAM
    assert result.n_valid_frames == 100

def test_wrong_shape_invalid():
    x = np.zeros((100, 62), dtype=np.float32)
    ts = np.arange(100, dtype=np.int64) * 40_000_000
    result = validate_stream(x, ts, 25.0, availability())
    assert result.stream_status == StreamStatus.INVALID_STREAM

def test_negative_blendshape_invalidates_frames():
    x = np.full((100, 63), 0.2, dtype=np.float32)
    x[0, 0] = -0.1
    ts = np.arange(100, dtype=np.int64) * 40_000_000
    result = validate_stream(x, ts, 25.0, availability())
    assert result.n_valid_frames == 99

def test_nan_invalidates_frame():
    x = np.full((100, 63), 0.2, dtype=np.float32)
    x[3, 4] = np.nan
    ts = np.arange(100, dtype=np.int64) * 40_000_000
    result = validate_stream(x, ts, 25.0, availability())
    assert result.n_valid_frames == 99

def test_nonmonotonic_invalid():
    x = np.full((100, 63), 0.2, dtype=np.float32)
    ts = np.arange(100, dtype=np.int64) * 40_000_000
    ts[5] = ts[3]
    ts[6] = ts[4]
    ts[7] = ts[2]
    result = validate_stream(x, ts, 25.0, availability())
    assert result.stream_status == StreamStatus.INVALID_STREAM

def test_velocity_uses_actual_timestamps():
    t = np.array([0, 40, 80, 120], dtype=np.int64) * 1_000_000
    x = np.zeros((4, 63), dtype=np.float64)
    x[:, 0] = [0.0, 0.04, 0.08, 0.12]
    valid = np.ones(4, dtype=bool)
    m = compute_window_metrics(x, t, valid, MeasurementConfig(max_gap_ms=100))
    assert np.isclose(m["vel"][0], 0.0)
