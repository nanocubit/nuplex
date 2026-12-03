import numpy as np
import pytest

from eval.measurement.types import (
    ChannelAvailability,
    ChannelStatus,
    DuplicateTimestampPolicy,
    MeasurementConfig,
    StreamStatus,
)
from eval.measurement.validation import validate_stream


def availability(not_measured=()):
    not_measured = frozenset(not_measured)
    return ChannelAvailability(frozenset(range(63)) - not_measured, not_measured)


def stream(n=100, step_ns=40_000_000):
    x = np.full((n, 63), 0.2, dtype=np.float32)
    ts = np.arange(n, dtype=np.int64) * step_ns
    return x, ts


def config(**kwargs):
    return MeasurementConfig(min_valid_duration_s=0.1, **kwargs)


def test_empty_and_single_frame_are_insufficient():
    x, ts = stream(0)
    empty = validate_stream(x, ts, 25.0, availability())
    assert empty.stream_status is StreamStatus.INSUFFICIENT_STREAM
    assert empty.total_temporal_support_s == 0

    x, ts = stream(1)
    single = validate_stream(x, ts, 25.0, availability())
    assert single.stream_status is StreamStatus.INSUFFICIENT_STREAM
    assert single.n_total_frames == 1


def test_wrong_face_token_dtype_and_unsigned_timestamps_rejected():
    x, ts = stream(5)
    assert validate_stream(x.astype(np.complex64), ts, 25, availability()).stream_status is StreamStatus.INVALID_STREAM
    assert validate_stream(x, ts.astype(np.uint64), 25, availability()).stream_status is StreamStatus.INVALID_STREAM
    assert validate_stream(x.astype(bool), ts, 25, availability()).stream_status is StreamStatus.INVALID_STREAM


def test_duplicate_default_rejects_and_keep_first_records_dropped_frames():
    x, ts = stream(6)
    ts[2] = ts[1]
    rejected = validate_stream(x, ts, 25, availability(), config=config())
    assert rejected.stream_status is StreamStatus.INVALID_STREAM

    kept = validate_stream(
        x, ts, 25, availability(), config=config(duplicate_timestamp_policy=DuplicateTimestampPolicy.KEEP_FIRST)
    )
    assert kept.stream_status is StreamStatus.VALID_STREAM
    assert kept.n_total_frames == 6
    assert kept.provenance["duplicate_timestamps_dropped"] == 1


def test_reverse_timestamps_are_invalid():
    x, ts = stream(5)
    ts[3], ts[4] = ts[4], ts[3]
    assert validate_stream(x, ts, 25, availability()).stream_status is StreamStatus.INVALID_STREAM


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_metric_values_invalidate_frame_and_channel(bad):
    x, ts = stream()
    x[10, 4] = bad
    result = validate_stream(x, ts, 25, availability(), config=config())
    assert result.n_valid_frames == 99
    assert result.channel_statuses[4] is ChannelStatus.CHANNEL_INVALID
    assert result.stream_status is StreamStatus.VALID_STREAM


def test_face_confidence_shape_or_values_are_invalid_input():
    x, ts = stream(5)
    assert validate_stream(x, ts, 25, availability(), np.ones((5, 1))).stream_status is StreamStatus.INVALID_STREAM
    for bad in (np.nan, np.inf, -0.1, 1.1):
        conf = np.ones(5)
        conf[2] = bad
        assert validate_stream(x, ts, 25, availability(), conf).stream_status is StreamStatus.INVALID_STREAM


def test_unknown_channel_nonfinite_does_not_invalidate_blendshape_stream():
    x, ts = stream()
    x[10, 58] = np.nan
    result = validate_stream(x, ts, 25, availability(), config=config())
    assert result.stream_status is StreamStatus.VALID_STREAM
    assert result.channel_statuses[58] is ChannelStatus.CHANNEL_INVALID
    assert result.n_valid_frames == 100


def test_unmeasured_unknown_channel_status_is_preserved():
    x, ts = stream()
    x[:, 60] = np.nan
    result = validate_stream(x, ts, 25, availability({60}), config=config())
    assert result.stream_status is StreamStatus.VALID_STREAM
    assert result.channel_statuses[60] is ChannelStatus.NOT_MEASURED


def test_large_gap_splits_segments_and_is_excluded_from_support():
    x, ts = stream(6)
    ts[3:] += 10_000_000_000
    result = validate_stream(x, ts, 25, availability(), config=config())
    assert result.stream_status is StreamStatus.VALID_STREAM
    assert result.segments == [(0, 3), (3, 6)]
    assert result.total_temporal_support_s == pytest.approx(0.16)
    assert result.valid_temporal_support_s == pytest.approx(0.16)


def test_long_invalid_run_does_not_count_as_valid_temporal_support():
    x, ts = stream(100)
    x[20:70, 0] = np.nan
    result = validate_stream(x, ts, 25, availability(), config=config(min_valid_frame_fraction=0.4))
    assert result.valid_temporal_support_s < result.total_temporal_support_s
    assert result.consecutive_invalid_duration_s == pytest.approx(1.96)
    assert result.channel_statuses[0] is ChannelStatus.CHANNEL_INVALID


def test_insufficient_temporal_support_uses_timestamps_not_nominal_fps():
    x, ts = stream(4, step_ns=20_000_000)
    result = validate_stream(x, ts, 1000, availability(), config=config(min_valid_duration_s=0.1))
    assert result.total_temporal_support_s == pytest.approx(0.06)
    assert result.stream_status is StreamStatus.INSUFFICIENT_STREAM


def test_timestamp_difference_overflow_is_not_mistaken_for_negative_or_gap():
    x = np.full((2, 63), 0.2, dtype=np.float64)
    ts = np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max], dtype=np.int64)
    result = validate_stream(x, ts, 25, availability(), config=config(max_gap_ms=1e20))
    assert result.stream_status is StreamStatus.INSUFFICIENT_STREAM
    assert result.segments == [(0, 1), (1, 2)]
    assert result.total_temporal_support_s == 0


def test_timestamp_boundaries_near_int64_max_do_not_overflow():
    x = np.full((3, 63), 0.2, dtype=np.float64)
    start = np.iinfo(np.int64).max - 80_000_000
    ts = np.array([start, start + 40_000_000, start + 80_000_000], dtype=np.int64)
    result = validate_stream(x, ts, 25, availability(), config=config())
    assert result.stream_status is StreamStatus.INSUFFICIENT_STREAM
    assert result.total_temporal_support_s == pytest.approx(0.08)
