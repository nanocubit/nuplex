# Measurement v0.2 mathematics and temporal contract

## Scope and status

This document describes the implemented Measurement baseline only. It does not certify
Nuplex or the other repository layers as production-ready. The Face Token envelope is
structurally fixed to `[T, 63]`; metrics in registry `0.2.0` use only channels `0..51`.
Channels `52..62` remain semantically unresolved and are excluded from these metrics.

## Active metric equations

Let `x[t,c]` be a valid value for frame `t` and blendshape channel `c`.
All statistics below assign equal weight to every valid frame; they do not weight by the
time interval represented by a frame.

- `std[c] = sqrt((1/N) * sum_t (x[t,c] - mean_t(x[:,c]))^2)`, population
  standard deviation with `ddof=0`.
- `range[c] = Q_linear(0.95, x[:,c]) - Q_linear(0.05, x[:,c])`. Quantiles use
  NumPy's empirical `method="linear"` interpolation.
- For eligible adjacent original frame pairs, `v[i,c] = (x[i+1,c]-x[i,c]) /
  ((timestamp[i+1]-timestamp[i])/1e9)`. `vel[c] = sqrt(mean_i(v[i,c]^2))`.
  This is RMS velocity, not standard deviation of velocity.

Velocity pairs require both frames valid, strictly positive actual `dt`, and `dt <=
max_gap_ms`. A masked frame is not removed and cannot be bridged to its next valid frame.
No clipping or imputation is performed. Insufficient samples or absence of eligible
velocity pairs yields an explicit insufficient result/error, not zero metrics.

## Time geometry

Windows are half-open intervals `[start_ns, end_ns)`. The first start is the first stream
timestamp. A frame exactly at `end_ns` belongs to the next window. Intervals use integer
nanosecond arithmetic; timestamp differences must not wrap at int64 boundaries.

A timestamp interval larger than `max_gap_ms` splits temporal support. Missing time across
a gap is not counted as valid observed time, and windows crossing a gap are marked
`INSUFFICIENT_WINDOW` rather than silently combining independent segments. The final
frame's support is bounded by one nominal sample interval; stream support is never
extrapolated beyond that limit.

## Missingness and status semantics

- Stream: `VALID_STREAM`, `INVALID_STREAM`, or `INSUFFICIENT_STREAM`.
- Channel: `MEASURED`, `NOT_MEASURED`, `CHANNEL_INVALID`, or `CHANNEL_INSUFFICIENT`.
- Window: `MEASURED` or `INSUFFICIENT_WINDOW`.

`NOT_MEASURED` is distinct from invalid measurements. Invalid and missing samples are not
converted to zeros. `INSUFFICIENT_WINDOW` is not a negative behavioral result and is
excluded from metric aggregation. `measure_stream` exposes no aggregate metric dictionary
when no windows are measured.

`valid_frame_fraction` is a frame-count fraction. Temporal coverage is separately
reported from supported intervals. Neither value should be interpreted as a replacement
for the other.

## Equal-frame weighting limitation

`std` and `range` weight each valid frame equally regardless of irregular sampling. There
is no duration-weighted distribution statistic in Measurement v0.2. `vel` uses actual
elapsed time in each finite difference but its RMS weights eligible differences equally;
it is not a time-integrated energy statistic.

## Active and blocked metrics

Active: `std`, `range`, `vel` only, with output shape `[52]`.

Not implemented and not present in the active registry: `hf`, `blink_rate`,
`blink_dur_ms`, `lr_corr`, `head_speed`, `gaze_sacc`, `still_frac`, `onset_rate`.
Their mathematical definitions and/or applicability are not fully confirmed. Metrics that
would depend on unknown channel semantics are blocked pending authoritative schema and
provenance.
