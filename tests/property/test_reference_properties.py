from hypothesis import given, strategies as st
from eval.reference.classification import classify_channel, ChannelClass

@given(st.floats(min_value=0, max_value=1), st.floats(min_value=0, max_value=1))
def test_classification_is_total_for_finite_unit_inputs(p, f):
    result = classify_channel(p, f)
    assert isinstance(result, ChannelClass)

@given(st.floats(min_value=0.1, max_value=1), st.floats(min_value=0.05, max_value=1))
def test_exercised_threshold_region(p, f):
    assert classify_channel(p, f) == ChannelClass.EXERCISED
