import numpy as np
import pytest

from eval.measurement.metrics import compute_window_metrics
from eval.measurement.types import MeasurementConfig


def inputs(values, times=None, valid=None):
    values = np.asarray(values, dtype=np.float64)
    x = np.full((len(values), 63), 0.25, dtype=np.float64)
    x[:, 0] = values
    timestamps = np.asarray(times if times is not None else np.arange(len(values)) * 100_000_000,
                            dtype=np.int64)
    mask = np.asarray(valid if valid is not None else np.ones(len(values), dtype=bool), dtype=bool)
    return x, timestamps, mask


def test_std_is_population_standard_deviation_with_independent_expected_value():
    x, ts, valid = inputs([0.0, 0.5, 1.0])
    result = compute_window_metrics(x, ts, valid)
    # mean = 0.5; population variance = (0.25 + 0 + 0.25) / 3.
    assert result["std"].shape == (52,)
    assert result["std"][0] == pytest.approx(np.sqrt(1.0 / 6.0))
    assert np.all(result["std"][1:] == 0.0)


def test_range_uses_linear_empirical_p05_and_p95():
    values = np.arange(20, dtype=np.float64) / 19.0
    x, ts, valid = inputs(values)
    result = compute_window_metrics(x, ts, valid)
    # Linear quantiles at ranks .95*(n-1)=18.05 and .05*(n-1)=.95.
    assert result["range"][0] == pytest.approx((18.05 - 0.95) / 19.0)
    assert result["range"].shape == (52,)


def test_velocity_is_rms_of_finite_differences_not_velocity_std():
    x, ts, valid = inputs([0.0, 0.1, 0.4], times=[0, 100_000_000, 300_000_000])
    result = compute_window_metrics(x, ts, valid)
    velocities = np.array([1.0, 1.5])
    assert result["vel"][0] == pytest.approx(np.sqrt(np.mean(velocities**2)))


def test_velocity_does_not_bridge_invalid_original_frame():
    x, ts, valid = inputs([0.0, 0.2, 0.9], valid=[True, False, True])
    x[1, 0] = np.nan  # masked invalid samples need not be finite
    with pytest.raises(ValueError, match="adjacent valid pair"):
        compute_window_metrics(x, ts, valid)


def test_velocity_skips_long_gaps_and_duplicate_timestamps():
    x, ts, valid = inputs([0.0, 0.2, 0.4, 0.6], times=[0, 100_000_000, 500_000_000, 500_000_000])
    result = compute_window_metrics(x, ts, valid, MeasurementConfig(max_gap_ms=200))
    # Only the first pair is eligible: 0.2 / 0.1 seconds.
    assert result["vel"][0] == pytest.approx(2.0)


def test_unknown_channels_are_not_part_of_metrics():
    x, ts, valid = inputs([0.0, 1.0])
    x[:, 60] = np.nan
    result = compute_window_metrics(x, ts, valid)
    assert all(value.shape == (52,) for value in result.values())


@pytest.mark.parametrize("values", [[0.0], [1.0]])
def test_single_valid_frame_is_explicitly_insufficient(values):
    x, ts, valid = inputs(values)
    with pytest.raises(ValueError, match="at least two valid frames"):
        compute_window_metrics(x, ts, valid)


def test_timestamp_extreme_subtraction_does_not_overflow_int64():
    x, _, valid = inputs([0.0, 1.0], times=[np.iinfo(np.int64).min, np.iinfo(np.int64).max])
    with pytest.raises(ValueError, match="adjacent valid pair"):
        compute_window_metrics(x, np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).max], dtype=np.int64), valid,
                               MeasurementConfig(max_gap_ms=100))


def test_invalid_shapes_dtypes_and_nonmonotonic_timestamps_are_rejected():
    x, ts, valid = inputs([0.0, 1.0])
    with pytest.raises(ValueError, match="shape"):
        compute_window_metrics(x[:, :62], ts, valid)
    with pytest.raises(ValueError, match="real numeric"):
        compute_window_metrics(x.astype(np.complex128), ts, valid)
    with pytest.raises(ValueError, match="signed integer"):
        compute_window_metrics(x, ts.astype(np.uint64), valid)
    with pytest.raises(ValueError, match="boolean"):
        compute_window_metrics(x, ts, valid.astype(np.int8))
    with pytest.raises(ValueError, match="monotonically"):
        compute_window_metrics(x, ts[::-1], valid)


def test_values_at_blendshape_range_boundaries_are_accepted_without_clipping():
    x, ts, valid = inputs([0.0, 1.0])
    result = compute_window_metrics(x, ts, valid)
    assert result["std"][0] == pytest.approx(0.5)
    assert result["range"][0] == pytest.approx(0.9)
    assert result["vel"][0] == pytest.approx(10.0)
