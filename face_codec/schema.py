from dataclasses import dataclass
@dataclass(frozen=True)
class FaceTokenSchema:
    version: str
    n_channels: int = 63
    blendshape_start: int = 0
    blendshape_stop: int = 52
    # Channels 52..62 remain semantically unresolved until source schema is verified.
