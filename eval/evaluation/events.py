from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class StateEvent:
    interaction_id: str
    generation_id: str
    sequence: int
    timestamp_ns: int
    state_code: int

def validate_barge_in_trace(events: Sequence[StateEvent], tau8: int = 8,
                            tau10: int = 10) -> tuple[bool, str]:
    if not events:
        return False, "empty event trace"
    interaction_ids = {e.interaction_id for e in events}
    generation_ids = {e.generation_id for e in events}
    if len(interaction_ids) != 1 or len(generation_ids) != 1:
        return False, "trace mixes interactions or generations"
    if any(b.sequence <= a.sequence for a, b in zip(events, events[1:])):
        return False, "sequence numbers are not strictly increasing"
    if any(b.timestamp_ns < a.timestamp_ns for a, b in zip(events, events[1:])):
        return False, "timestamps are not monotonic"
    i8 = next((i for i, e in enumerate(events) if e.state_code == tau8), None)
    if i8 is None:
        return False, "DUAL entry τ8 not found"
    i10 = next((i for i, e in enumerate(events) if e.state_code == tau10), None)
    if i10 is None:
        return False, "resume τ10 not found"
    if i8 >= i10:
        return False, "τ8 must precede τ10"
    return True, "ordered τ8→τ10 observed; full FSM path still requires versioned transition contract"
