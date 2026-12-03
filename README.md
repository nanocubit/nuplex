# Nuplex v0.2

Nuplex is a research codebase for realtime multimodal interaction. This repository is an
initial implementation baseline, not a claim that the complete realtime system or all
model components are production-ready.

## Implemented in this baseline

- Face-stream structural validation and timestamp-aware segmentation.
- Explicit stream-level and channel-level measurement statuses.
- Window metrics for ARKit blendshape channels only.
- Reference presence aggregation and channel classification.
- Subject-disjoint split validation and subject-level bootstrap primitives.
- Evaluation result types with `cannot_decide` semantics.
- Ordered event-trace validation and right-censored stop-latency estimation.
- Unit and property-based tests.

## Deliberately blocked pending source evidence

The 63-channel layout is treated as a structural transport shape only. The repository
does **not** infer that channels 52–62 have confirmed semantics. Head pose, translation,
and gaze metrics are not computed. Channel 51 is not hard-coded as unavailable: that
claim must be verified against the authoritative FaceContract source and producer.

The current implementation computes blendshape metrics only for channels 0–51 and
requires an explicit `ChannelAvailability` declaration. It rejects non-finite values
and values outside `[0, 1]` for declared ARKit blendshape channels.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Repository layout

- `contracts/` normative and provisional interface contracts.
- `nuplex/` runtime/model package boundaries.
- `eval/` measurement, reference, calibration and evaluation.
- `face_codec/` face representation codec boundary.
- `training/` training entry points and shared utilities.
- `configs/` example configuration.
- `tests/` conformance and regression tests.
- `docs/` design notes and implementation status.

## Important status semantics

A measurement failure is not a negative candidate evaluation. `INSUFFICIENT_STREAM`,
`INVALID_STREAM`, missing calibration, and evaluation errors are represented separately.
A gate may return `cannot_decide`; it must not silently turn missing evidence into FAIL.

## License

No open-source license is granted by this repository yet. Set the intended license and
ownership terms before publishing it publicly.
