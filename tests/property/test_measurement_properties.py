import numpy as np
from hypothesis import given, strategies as st

from eval.measurement.metrics import compute_window_metrics


@st.composite
def metric_inputs(draw):
    values = draw(st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
                           min_size=2, max_size=30))
    x = np.zeros((len(values), 63), dtype=np.float64)
    x[:, 0] = values
    timestamps = np.arange(len(values), dtype=np.int64) * 40_000_000
    return x, timestamps, np.ones(len(values), dtype=bool), np.asarray(values)


@given(metric_inputs())
def test_std_is_nonnegative_and_invariant_to_frame_permutation(inputs):
    x, ts, valid, values = inputs
    result = compute_window_metrics(x, ts, valid)
    order = np.arange(len(values))[::-1]
    permuted = compute_window_metrics(x[order], ts[order], valid[order]) if False else None
    # Keep timestamps increasing while permuting only the sample values for std/range.
    permuted_x = x.copy()
    permuted_x[:, 0] = values[order]
    permuted_result = compute_window_metrics(permuted_x, ts, valid)
    assert result["std"][0] >= 0
    assert np.isclose(result["std"][0], permuted_result["std"][0], rtol=1e-12, atol=1e-12)
    assert np.isclose(result["range"][0], permuted_result["range"][0], rtol=1e-12, atol=1e-12)


@given(metric_inputs())
def test_range_is_nonnegative_and_bounded_by_full_range(inputs):
    x, ts, valid, values = inputs
    result = compute_window_metrics(x, ts, valid)
    robust_range = result["range"][0]
    assert robust_range >= 0
    assert robust_range <= float(np.max(values) - np.min(values)) + 1e-12


@given(metric_inputs(), st.lists(st.floats(allow_nan=False, allow_infinity=False), min_size=11, max_size=11))
def test_metrics_do_not_depend_on_channels_outside_zero_to_51(inputs, unrelated):
    x, ts, valid, _ = inputs
    baseline = compute_window_metrics(x, ts, valid)
    changed = x.copy()
    changed[:, 52:] = np.asarray(unrelated)[None, :]
    result = compute_window_metrics(changed, ts, valid)
    for name in baseline:
        np.testing.assert_array_equal(result[name], baseline[name])
