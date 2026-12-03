from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]

FACE_TOKEN_CHANNELS = 63
METRIC_CHANNELS = 52


class StreamStatus(str, Enum):
    VALID_STREAM = "VALID_STREAM"
    INVALID_STREAM = "INVALID_STREAM"
    INSUFFICIENT_STREAM = "INSUFFICIENT_STREAM"


class ChannelStatus(str, Enum):
    MEASURED = "MEASURED"
    NOT_MEASURED = "NOT_MEASURED"
    CHANNEL_INVALID = "CHANNEL_INVALID"
    CHANNEL_INSUFFICIENT = "CHANNEL_INSUFFICIENT"


class DuplicateTimestampPolicy(str, Enum):
    REJECT = "reject"
    KEEP_FIRST = "keep_first"


@dataclass(frozen=True)
class ChannelAvailability:
    """Exhaustive producer availability declaration for the 63-channel envelope."""

    measured_channels: frozenset[int]
    not_measured_channels: frozenset[int] = frozenset()
    reasons: Mapping[int, str] = field(default_factory=dict)

    def validate(self, n_channels: int = FACE_TOKEN_CHANNELS) -> None:
        if n_channels != FACE_TOKEN_CHANNELS:
            raise ValueError(f"channel availability schema is fixed at {FACE_TOKEN_CHANNELS} channels")
        measured = frozenset(self.measured_channels)
        not_measured = frozenset(self.not_measured_channels)
        all_indices = measured | not_measured
        if any(not isinstance(i, int) or isinstance(i, bool) for i in all_indices):
            raise ValueError("channel indices must be integers")
        if any(i < 0 or i >= FACE_TOKEN_CHANNELS for i in all_indices):
            raise ValueError("channel index outside schema")
        if measured & not_measured:
            raise ValueError("channel cannot be both measured and not measured")
        if measured | not_measured != frozenset(range(FACE_TOKEN_CHANNELS)):
            raise ValueError("availability must account for every channel")
        if any(i not in range(FACE_TOKEN_CHANNELS) for i in self.reasons):
            raise ValueError("availability reason references a nonexistent channel")
        if any(not isinstance(reason, str) or not reason.strip() for reason in self.reasons.values()):
            raise ValueError("availability reasons must be non-empty strings")


@dataclass(frozen=True)
class MeasurementConfig:
    # The envelope is structural and cannot be changed by a measurement configuration.
    expected_channels: int = FACE_TOKEN_CHANNELS
    blendshape_channels: tuple[int, ...] = tuple(range(METRIC_CHANNELS))
    min_valid_duration_s: float = 2.0
    min_valid_frame_fraction: float = 0.5
    max_gap_ms: float = 100.0
    face_conf_threshold: float | None = 0.5
    range_tolerance: float = 1e-5
    window_s: float = 2.0
    hop_s: float = 0.5
    min_window_valid_frames: int = 2
    min_window_valid_fraction: float = 0.5
    min_window_temporal_coverage_fraction: float = 0.5
    range_low_quantile: float = 0.05
    range_high_quantile: float = 0.95
    duplicate_timestamp_policy: DuplicateTimestampPolicy = DuplicateTimestampPolicy.REJECT
    metric_registry_version: str = "0.2.0"

    def __post_init__(self) -> None:
        if self.expected_channels != FACE_TOKEN_CHANNELS:
            raise ValueError(f"expected_channels is fixed at {FACE_TOKEN_CHANNELS}")
        if not self.blendshape_channels:
            raise ValueError("blendshape_channels must not be empty")
        if any(
            not isinstance(channel, int) or isinstance(channel, bool)
            or channel < 0 or channel >= METRIC_CHANNELS
            for channel in self.blendshape_channels
        ):
            raise ValueError("measurement channels must be integers in 0..51")
        if len(set(self.blendshape_channels)) != len(self.blendshape_channels):
            raise ValueError("blendshape_channels must not contain duplicates")

        positive = {
            "min_valid_duration_s": self.min_valid_duration_s,
            "max_gap_ms": self.max_gap_ms,
            "window_s": self.window_s,
            "hop_s": self.hop_s,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        if not isinstance(self.min_window_valid_frames, int) or isinstance(
            self.min_window_valid_frames, bool
        ) or self.min_window_valid_frames <= 0:
            raise ValueError("min_window_valid_frames must be a positive integer")

        fractions = {
            "min_valid_frame_fraction": self.min_valid_frame_fraction,
            "min_window_valid_fraction": self.min_window_valid_fraction,
            "min_window_temporal_coverage_fraction": self.min_window_temporal_coverage_fraction,
        }
        for name, value in fractions.items():
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")

        if self.face_conf_threshold is not None and (
            not math.isfinite(self.face_conf_threshold)
            or not 0 <= self.face_conf_threshold <= 1
        ):
            raise ValueError("face_conf_threshold must be finite and in [0, 1]")
        if not math.isfinite(self.range_tolerance) or self.range_tolerance < 0:
            raise ValueError("range_tolerance must be finite and non-negative")
        if (
            not math.isfinite(self.range_low_quantile)
            or not math.isfinite(self.range_high_quantile)
            or not 0 <= self.range_low_quantile < self.range_high_quantile <= 1
        ):
            raise ValueError("range quantiles must satisfy 0 <= low < high <= 1")
        try:
            policy = DuplicateTimestampPolicy(self.duplicate_timestamp_policy)
        except (TypeError, ValueError) as exc:
            raise ValueError("duplicate_timestamp_policy must be 'reject' or 'keep_first'") from exc
        object.__setattr__(self, "duplicate_timestamp_policy", policy)
        if not isinstance(self.metric_registry_version, str) or not self.metric_registry_version.strip():
            raise ValueError("metric_registry_version must be a non-empty string")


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
