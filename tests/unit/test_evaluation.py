from eval.evaluation.results import decide_gate, EvaluationStatus, GateDecision
from eval.evaluation.events import StateEvent, validate_barge_in_trace
from eval.evaluation.survival import summarize_stop_latency

def test_insufficient_is_cannot_decide():
    result = decide_gate("INSUFFICIENT_STREAM", "CALIBRATED", EvaluationStatus.FAIL)
    assert result.decision == GateDecision.CANNOT_DECIDE

def test_barge_in_order():
    events = [
        StateEvent("i", "g", 1, 10, 8),
        StateEvent("i", "g", 2, 20, 10),
    ]
    assert validate_barge_in_trace(events)[0]
    reversed_events = [events[1], events[0]]
    assert not validate_barge_in_trace(reversed_events)[0]

def test_censored_stop_latency():
    result = summarize_stop_latency([0.1, 0.2, 0.3], [True, False, True])
    assert result.events == 2
    assert result.censored == 1
    assert result.p50 is not None
