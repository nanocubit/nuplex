from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

class StreamStatus(str, Enum):
    VALID_STREAM = "VALID_STREAM"
    INVALID_STREAM = "INVALID_STREAM"
    INSUFFICIENT_STREAM = "INSUFFICIENT_STREAM"

class ChannelStatus(str, Enum):
    MEASURED = "MEASURED"
    NOT_MEASURED = "NOT_MEASURED"
    CHANNEL_INVALID = "CHANNEL_INVALID"
    CHANNEL_INSUFFICIENT = "CHANNEL_INSUFFICIENT"

@dataclass(frozen=True)
class ChannelAvailability:
    measured_channels: frozenset[int]
    not_measured_channels: frozenset[int] = frozenset()
    reasons: Mapping[int, str] = field(default_factory=dict)

    def validate(self, n_channels: int = 63) -> None:
        all_indices = self.measured_channels | self.not_measured_channels
        if any(i < 0 or i >= n_channels for i in all_indices):
            raise ValueError("channel index outside schema")
        if self.measured_channels & self.not_measured_channels:
            raise ValueError("channel cannot be both measured and not measured")
        if self.measured_channels | self.not_measured_channels != frozenset(range(n_channels)):
            raise ValueError("availability must account for every channel")

@dataclass(frozen=True)
class MeasurementConfig:
    expected_channels: int = 63
    blendshape_channels: tuple[int, ...] = tuple(range(52))
    min_valid_duration_s: float = 2.0
    min_valid_frame_fraction: float = 0.5
    max_gap_ms: float = 100.0
    face_conf_threshold: float | None = 0.5
    range_tolerance: float = 1e-5
    window_s: float = 2.0
    hop_s: float = 0.5

    def __post_init__(self) -> None:
        if self.expected_channels <= 0:
            raise ValueError("expected_channels must be positive")
        if self.min_valid_duration_s <= 0 or self.window_s <= 0 or self.hop_s <= 0:
            raise ValueError("durations must be positive")
        if not 0 <= self.min_valid_frame_fraction <= 1:
            raise ValueError("min_valid_frame_fraction must be in [0, 1]")
        if self.max_gap_ms <= 0:
            raise ValueError("max_gap_ms must be positive")
        if self.face_conf_threshold is not None and not 0 <= self.face_conf_threshold <= 1:
            raise ValueError("face_conf_threshold must be in [0, 1]")

@dataclass
class MeasurementResult:
    stream_status: StreamStatus
    stream_reason: str | None
    n_valid_frames: int
    n_total_frames: int
    valid_frame_fraction: float
    consecutive_invalid_duration_s: float
    channel_statuses: tuple[ChannelStatus, ...]
    channel_reasons: tuple[str | None, ...]
    metrics: dict[str, NDArray[np.float64]] | None = None
    windows: list[dict] = field(default_factory=list)
    segments: list[tuple[int, int]] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
