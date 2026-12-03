from typing import Protocol, Any
class BackboneAdapter(Protocol):
    """Adapter must call a real pretrained causal decoder; random fallback is forbidden."""
    def forward_hidden(self, input_ids: Any, attention_mask: Any = None) -> Any: ...
