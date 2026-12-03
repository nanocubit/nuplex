from dataclasses import dataclass, field
from enum import Enum
from typing import Any

class EvaluationStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    MEASUREMENT_INVALID = "MEASUREMENT_INVALID"
    UNCALIBRATED = "UNCALIBRATED"
    EVALUATION_FAILED = "EVALUATION_FAILED"

class GateDecision(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    CANNOT_DECIDE = "cannot_decide"

@dataclass
class IndividualResult:
    session_id: str
    status: EvaluationStatus
    coverage: float | None = None
    hard_fail: list[str] = field(default_factory=list)
    spurious: list[str] = field(default_factory=list)
    fail_reasons: dict[str, Any] = field(default_factory=dict)

@dataclass
class GateResult:
    measurement_status: str
    calibration_status: str
    evaluation_status: EvaluationStatus
    decision: GateDecision
    reason: str | None = None
    individual_results: list[IndividualResult] = field(default_factory=list)

def decide_gate(measurement_status: str, calibration_status: str,
                evaluation_status: EvaluationStatus) -> GateResult:
    if measurement_status == "INVALID_STREAM":
        return GateResult(measurement_status, calibration_status,
                          EvaluationStatus.MEASUREMENT_INVALID,
                          GateDecision.CANNOT_DECIDE, "measurement stream invalid")
    if measurement_status == "INSUFFICIENT_STREAM":
        return GateResult(measurement_status, calibration_status,
                          EvaluationStatus.INSUFFICIENT_EVIDENCE,
                          GateDecision.CANNOT_DECIDE, "insufficient measurement evidence")
    if calibration_status != "CALIBRATED":
        return GateResult(measurement_status, calibration_status,
                          EvaluationStatus.UNCALIBRATED,
                          GateDecision.CANNOT_DECIDE, "calibration is not valid")
    if evaluation_status == EvaluationStatus.PASS:
        decision = GateDecision.PASS
    elif evaluation_status == EvaluationStatus.FAIL:
        decision = GateDecision.FAIL
    else:
        decision = GateDecision.CANNOT_DECIDE
    return GateResult(measurement_status, calibration_status, evaluation_status, decision)
