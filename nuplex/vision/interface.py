from typing import Protocol, Any
class VisionResampler(Protocol):
    """Vision tokens are grouped per tick; attention batch/time dimensions must agree."""
    def forward(self, frames: Any) -> Any: ...
