from __future__ import annotations
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any
import json

class CalibrationStatus(str, Enum):
    CALIBRATED = "CALIBRATED"
    UNCALIBRATED = "UNCALIBRATED"
    TARGET_UNREACHABLE = "TARGET_UNREACHABLE"
    REFERENCE_UNDERCOVERED = "REFERENCE_UNDERCOVERED"

@dataclass
class BandArtifact:
    schema_version: str
    contract_version: str
    metric_registry_version: str
    data_manifest_sha256: str
    split_manifest_sha256: str
    n_subjects: int
    parameters: dict[str, Any]
    metric_bounds: dict[str, Any]
    status: CalibrationStatus
    calibration_reason: str | None = None

    def to_json(self) -> str:
        data = asdict(self)
        data["status"] = self.status.value
        return json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
