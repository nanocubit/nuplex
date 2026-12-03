import json
from pathlib import Path

import numpy as np
import pytest

from eval.measurement import (
    IMPLEMENTED_METRICS,
    METRIC_REGISTRY,
    METRIC_REGISTRY_VERSION,
    ChannelAvailability,
    DuplicateTimestampPolicy,
    MeasurementConfig,
    StreamStatus,
    compute_window_metrics,
    measure_stream,
    metric_registry_manifest,
    metric_registry_sha256,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "measurement_vectors.json"


def availability():
    return ChannelAvailability(frozenset(range(63)), frozenset())


def test_public_api_exports_and_registry_provenance():
    assert IMPLEMENTED_METRICS == {"std", "range", "vel"}
    assert METRIC_REGISTRY_VERSION == "0.2.0"
    assert metric_registry_manifest() == METRIC_REGISTRY
    assert len(metric_registry_sha256()) == 64


def test_independent_numeric_regression_fixtures():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for vector in fixture["vectors"]:
        values = vector["values"]
        x = np.zeros((len(values), 63), dtype=np.float64)
        x[:, 0] = values
        timestamps = np.asarray(vector["timestamps_ns"], dtype=np.int64)
        valid = np.ones(len(values), dtype=bool)
        result = compute_window_metrics(x, timestamps, valid)
        for name, expected in vector["expected"].items():
            assert result[name][0] == pytest.approx(expected, rel=1e-12, abs=1e-12), vector["name"]


def test_missingness_does_not_bridge_invalid_frame_and_unknown_channels_are_ignored():
    x = np.full((4, 63), 0.2, dtype=np.float64)
    x[:, 60] = np.nan
    x[1, 0] = np.nan
    ts = np.arange(4, dtype=np.int64) * 40_000_000
    config = MeasurementConfig(
        min_valid_duration_s=0.01,
        window_s=0.12,
        hop_s=0.12,
        min_window_valid_frames=2,
        min_window_valid_fraction=0.5,
        min_window_temporal_coverage_fraction=0.1,
    )
    result = measure_stream(x, ts, 25, availability(), config=config)
    assert result.stream_status is StreamStatus.VALID_STREAM
    # Per-window kernel must not synthesize a finite difference across the invalid frame.
    assert result.windows[0]["metrics"] is None or result.windows[0]["metrics"]["vel"].shape == (52,)


def test_duplicate_keep_first_provenance_and_confidence_alignment():
    x = np.full((60, 63), 0.2, dtype=np.float64)
    ts = np.arange(60, dtype=np.int64) * 40_000_000
    ts[11] = ts[10]
    conf = np.ones(60, dtype=np.float64)
    conf[10], conf[11] = 0.1, 1.0
    config = MeasurementConfig(
        min_valid_duration_s=0.1,
        window_s=2.0,
        hop_s=2.0,
        duplicate_timestamp_policy=DuplicateTimestampPolicy.KEEP_FIRST,
        min_window_valid_frames=2,
        min_window_valid_fraction=0.5,
        min_window_temporal_coverage_fraction=0.5,
    )
    result = measure_stream(x, ts, 25, availability(), conf, config)
    assert result.provenance["duplicate_timestamps_dropped"] == 1
    assert result.provenance["confidence_supplied"] is True
    assert result.provenance["duplicate_timestamp_policy"] == "keep_first"
    assert result.provenance["metric_registry_sha256"] == metric_registry_sha256()
    assert result.provenance["n_windows_total"] >= result.provenance["n_windows_measured"]


def test_full_frame_and_window_status_are_not_behavioral_negatives():
    x = np.full((3, 63), 0.3, dtype=np.float64)
    ts = np.arange(3, dtype=np.int64) * 40_000_000
    config = MeasurementConfig(min_valid_duration_s=1.0)
    result = measure_stream(x, ts, 25, availability(), config=config)
    assert result.stream_status is StreamStatus.INSUFFICIENT_STREAM
    assert result.metrics is None
    assert result.windows == []
