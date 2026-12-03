from eval.measurement.types import ChannelAvailability
import pytest

def test_availability_must_cover_all_channels():
    a = ChannelAvailability(frozenset(range(52)), frozenset())
    with pytest.raises(ValueError):
        a.validate(63)
