# NU PLEX_V0.2_CONTRACTS.md

**Version:** 0.2.0-R2  
**Date:** 2026-12-03  
**Status:** Draft for review  
**Owner:** TBD

> This is a draft contract. Normative labels in this document describe intended
> requirements; they do not imply that unresolved source-schema assumptions have
> been verified.

## Status labels

| Status | Meaning |
|---|---|
| NORMATIVE | Required contract once the source schema and semantics are verified. |
| PROVISIONAL | Initial parameter or method requiring independent empirical validation. |
| TBD | Insufficient evidence; implementation must fail closed or omit the metric. |

## 0. Schema and provenance

### 0.1 Structural face-token envelope

**NORMATIVE:** `face_tokens` has shape `[T, 63]`, dtype float32-compatible.
The exact meaning of channels 52–62 remains TBD until the authoritative producer schema
and its version/hash are recorded.

Intended layout (not all semantics verified):

- 0–51: ARKit-52 blendshape intensities, expected range `[0, 1]`.
- 52–54: head pose — TBD units, coordinate frame and ordering.
- 55–57: head translation — TBD units and coordinate frame.
- 58–62: gaze — TBD semantics.

### 0.2 Versioning

A change to channel count, channel meaning, or coordinate frame is breaking and requires
a major schema version. Range refinements require an explicit compatibility statement;
they are not automatically assumed backward-compatible. A migration must identify source
and target versions and be tested on fixtures.

### 0.3 Provenance

Every dataset/session must preserve producer, producer version, tracker, tracker version,
corpus identity, source dataset, synthetic/real designation, identity scope, and per-channel
noise-floor metadata when available. Unknown provenance is not silently promoted to
production provenance.

## 1. Measurement contract

### 1.1 Statuses

Stream status: `VALID_STREAM`, `INVALID_STREAM`, `INSUFFICIENT_STREAM`.

Per-channel status: `MEASURED`, `NOT_MEASURED`, `CHANNEL_INVALID`,
`CHANNEL_INSUFFICIENT`.

These are separate levels. A valid stream may contain channels that are not measured.

### 1.2 Input

- `face_tokens`: `[T, 63]`
- `timestamps_ns`: `[T]`, strictly increasing after duplicate handling
- `fps`: positive nominal sampling frequency
- `face_conf`: optional `[T]`; if omitted, confidence filtering is disabled and the
  absence is recorded in provenance (it is not replaced by a fabricated confidence).

Timestamps are the timebase for derivatives and segmentation. A configured maximum gap
splits a stream into segments. No derivative is computed across a gap.

### 1.3 Frame validation

All values used by a metric must be finite. Declared blendshape channels must satisfy
`-range_tolerance <= x <= 1 + range_tolerance`; values are clipped only when an explicit
normalization policy authorizes it. The default policy is reject, not clip.

If `face_conf` is supplied, it must be finite and in `[0, 1]`. A provisional threshold
may mark frames invalid; the threshold is configuration, not a universal constant.

### 1.4 Metric registry

Each metric definition must declare scope, shape, units, required channels, temporal
support, missing-data policy and formula version. Scalar metrics must not be coerced into
63-element vectors.

This baseline implements `std`, robust `range (p95-p05)`, and timestamp-aware `vel`
for channels 0–51. `hf`, blink, left/right correlation, head motion, gaze, stillness and
onset metrics remain disabled until their full algorithmic definitions and applicability
are validated.

### 1.5 Window/session aggregation

Window boundaries are time-based. A window is valid for a metric only if all required
channels are measured and the metric's minimum valid-frame requirement is met.
Session aggregation must retain the number of eligible windows and must not treat
missing metric values as zeros.

## 2. Reference contract

For each subject/session/channel/metric retain:
- maximum intensity,
- fraction of eligible windows above a metric-specific threshold,
- presence indicator,
- eligible-window denominator.

Generalization statistics weight subjects equally, not sessions equally. When a subject
has multiple sessions, session-level values are first aggregated within subject using a
declared rule. Thresholds for `EXERCISED`, `RARE`, and `ABSENT` remain provisional until
validated on independent subjects.

`ABSENT` means not observed in the reference sample; it does not mean the person lacks
the ability.

## 3. Calibration contract

The split unit for generalization is subject. No subject may occur in both training and
held-out validation/test partitions. Hyperparameter selection and final performance
estimation must use separate data, or nested subject-disjoint validation.

Bootstrap resampling is performed at subject level. A calibration artifact records the
source contract version, metric registry version, data manifest hash, split manifest,
parameters, uncertainty estimates, and calibration status.

`CALIBRATED` is not allowed when target criteria are unmet or the independent validation
set is missing.

## 4. Evaluation contract

Individual results are preserved when cohort results are computed. Individual status is
one of `PASS`, `FAIL`, `INSUFFICIENT_EVIDENCE`, `MEASUREMENT_INVALID`,
`UNCALIBRATED`, or `EVALUATION_FAILED`.

Gate decision is `pass`, `fail`, or `cannot_decide`. Insufficient evidence and invalid
measurement map to `cannot_decide`, not to a negative candidate result.

## 5. Realtime event contract

Event traces are scoped to one interaction and one generation. Events carry monotonic
timestamps, sequence numbers and generation identifiers. A successful barge-in is
validated against the complete state-machine trace, not membership of event codes alone.
The precise meanings and permitted transition paths for τ8, τ9 and τ10 must be tied to a
versioned FSM contract before the test is marked normative.

Stop-latency analysis records eligible, successful and right-censored observations.
Ordinary percentiles over successful observations alone are prohibited. Kaplan–Meier
quantiles are null when the survival curve does not reach the corresponding probability.

## 6. Mandatory invariants

1. Temporal integrity: no derivative or frequency estimate crosses a data gap.
2. Statistical independence: held-out subjects do not appear in calibration data.
3. Uncertainty preservation: missing/invalid evidence is not converted into FAIL.
4. Individual preservation: cohort aggregation never erases individual outcomes.
5. Provenance: every derived artifact identifies its source manifest and contract version.
6. No fabricated semantics: TBD channels do not enter physical metrics.

## 7. Implementation note

The Python implementation is intentionally stricter than the draft where source evidence
is missing. In particular, it does not hard-code channel 51 as `tongueOut`, does not
assume confidence exists, and does not compute metrics for channels 52–62.
