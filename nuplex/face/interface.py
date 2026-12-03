from typing import Protocol, Any
class FaceGenerator(Protocol):
    """Predicts all face slots in parallel within a tick; time remains causal across ticks."""
    def forward_tick(self, text_hidden: Any, previous_face_state: Any) -> Any: ...
