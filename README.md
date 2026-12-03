# Nuplex v0.2 baseline

Nuplex is a research codebase for real-time multimodal interaction. This repository is
**not** a production-ready end-to-end system. The currently implemented Measurement
component is a limited v0.2 baseline; other layers retain their own implementation and
validation gaps.

## Measurement v0.2 baseline

The active versioned metric registry is `0.2.0` and contains only `std`, `range`, and
`vel` for blendshape channels `0..51`. The structural Face Token envelope is `[T, 63]`.
The semantics of channels `52..62` remain unconfirmed and they do not participate in
blendshape metrics.

- `std`: population standard deviation (`ddof=0`), with equal weight per valid frame.
- `range`: linearly interpolated empirical `P95 - P05`, equal weight per valid frame.
- `vel`: root mean square of finite-difference velocities for adjacent valid frames,
  using actual timestamp deltas and excluding pairs across configured gaps.

Window intervals are half-open `[start_ns, end_ns)`. Timestamp gaps are not treated as
observations. Missing or invalid values are not imputed or replaced by zero. A stream may
be invalid or insufficient; an individual window may be `INSUFFICIENT_WINDOW`. Such a
status is missing/insufficient evidence, not a negative behavioral result.

All frame-distribution metrics are frame-weighted. They are **not duration-weighted**;
there is no duration-weighted standard deviation or quantile statistic in this baseline.

See [Measurement mathematics](docs/MEASUREMENT_MATHEMATICS.md),
[release notes](docs/MEASUREMENT_RELEASE_NOTES.md), and
[implementation status](docs/IMPLEMENTATION_STATUS.md) for formulas, limitations and
blocked work.

## Development and tests

Install the development extra, which includes Hypothesis, and run tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest -ra
```

Property tests import Hypothesis directly; they are not silently skipped if the dev
extra is missing. A missing dependency is a test collection failure, not a passing test.

## Other project layers

Reference, Calibration, Evaluation, model integration, codecs, and realtime interfaces are
not declared production-ready by implementation of this Measurement baseline. Unknown
channel semantics, calibration evidence, model artifacts, and end-to-end runtime evidence
remain separate requirements.
