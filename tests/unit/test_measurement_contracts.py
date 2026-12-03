import math

import pytest

from eval.measurement.types import (
    ChannelAvailability,
    DuplicateTimestampPolicy,
    MeasurementConfig,
)


def test_channel_availability_exhaustively_accounts_for_63_channels():
    ChannelAvailability(frozenset(range(52)), frozenset(range(52, 63))).validate()


@pytest.mark.parametrize(
    "measured,not_measured",
    [
        (frozenset(range(52)), frozenset()),
        (frozenset(range(63)), frozenset({62})),
        (frozenset(range(62)) | {63}, frozenset({62})),
        (frozenset(range(62)), frozenset({-1})),
    ],
)
def test_channel_availability_rejects_incomplete_overlap_or_invalid_indices(measured, not_measured):
    with pytest.raises(ValueError):
        ChannelAvailability(measured, not_measured).validate()


def test_channel_availability_rejects_reason_for_nonexistent_channel():
    with pytest.raises(ValueError, match="reason references"):
        ChannelAvailability(frozenset(range(63)), reasons={63: "unknown"}).validate()


def test_measurement_config_default_contracts():
    config = MeasurementConfig()
    assert config.expected_channels == 63
    assert config.blendshape_channels == tuple(range(52))
    assert config.duplicate_timestamp_policy is DuplicateTimestampPolicy.REJECT


@pytest.mark.parametrize(
    "kwargs",
    [
        {"expected_channels": 62},
        {"blendshape_channels": (0, 52)},
        {"min_valid_duration_s": math.inf},
        {"max_gap_ms": math.nan},
        {"window_s": 0},
        {"hop_s": -1},
        {"min_window_valid_frames": 0},
        {"min_valid_frame_fraction": math.nan},
        {"min_window_valid_fraction": 1.01},
        {"min_window_temporal_coverage_fraction": -0.01},
        {"face_conf_threshold": math.inf},
        {"face_conf_threshold": -0.01},
        {"range_tolerance": math.nan},
        {"range_tolerance": -0.1},
        {"range_low_quantile": 0.95, "range_high_quantile": 0.05},
        {"range_high_quantile": 1.01},
        {"duplicate_timestamp_policy": "silently_average"},
        {"metric_registry_version": "  "},
    ],
)
def test_measurement_config_rejects_invalid_boundary_values(kwargs):
    with pytest.raises(ValueError):
        MeasurementConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_valid_frame_fraction": 0.0},
        {"min_window_valid_fraction": 1.0},
        {"min_window_temporal_coverage_fraction": 0.0},
        {"face_conf_threshold": 0.0},
        {"range_low_quantile": 0.0, "range_high_quantile": 1.0},
        {"duplicate_timestamp_policy": "keep_first"},
    ],
)
def test_measurement_config_accepts_inclusive_valid_boundaries(kwargs):
    assert MeasurementConfig(**kwargs)
