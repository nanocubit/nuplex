from dataclasses import dataclass
@dataclass(frozen=True)
class RealtimePacket:
    session_id: str
    sequence: int
    timestamp_ns: int
    tick: int
    modality: str
    generation_id: str
    payload: bytes
