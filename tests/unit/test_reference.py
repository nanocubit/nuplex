from eval.reference.presence import session_presence, subject_weighted_prevalence
from eval.reference.classification import classify_channel, ChannelClass

def test_presence():
    p = session_presence([0.1, 0.2, 0.3, 0.4, 0.5], 0.25)
    assert p.intensity == 0.5
    assert p.active_window_fraction == 0.6
    assert p.present

def test_classification():
    assert classify_channel(0.15, 0.2) == ChannelClass.EXERCISED
    assert classify_channel(0.15, 0.02) == ChannelClass.RARE
    assert classify_channel(0.05, 0.8) == ChannelClass.ABSENT

def test_subject_weighting_not_session_weighting():
    from eval.reference.presence import SessionPresence
    data = {
        "A": [SessionPresence(1, 1, True, 10)] * 10,
        "B": [SessionPresence(0, 0, False, 10)],
    }
    prevalence, _ = subject_weighted_prevalence(data)
    assert prevalence == 0.5
