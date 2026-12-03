# NU PLEX v0.2 contracts

**Version:** 0.2.0-R2  
**Date:** 2026-12-03  
**Status:** Draft for review

This contract describes intended behavior, not production readiness of the whole Nuplex
system. A semantic assumption not supported by an authoritative producer schema remains
blocked and must not be inferred.

## Face Token envelope and channel semantics

`face_tokens` has structural shape `[T, 63]` and a real numeric dtype. The active
Measurement v0.2 metric registry uses channels `0..51` only. The meanings of channels
`52..62` are unconfirmed and those channels do not enter blendshape metrics.

## Active Measurement metrics

The versioned registry `0.2.0` contains only:

- `std`: population standard deviation, `ddof=0`, equal weight per valid frame.
- `range`: empirical `Q95-Q05` with linear interpolation, equal weight per valid frame.
- `vel`: RMS finite-difference velocity using actual positive timestamp deltas; only
  original adjacent valid pairs with `dt <= max_gap_ms` qualify.

All outputs have shape `[52]`. No clipping or imputation is authorized. `std` and `range`
are frame-weighted, not duration-weighted. `vel` uses actual `dt` but equally weights
eligible differences in its RMS.

## Time windows and missing data

Windows use half-open geometry `[start_ns, end_ns)` and first start at the first timestamp.
A frame on the right boundary is assigned to the next interval. Intervals exceeding
`max_gap_ms` split temporal support; missing time does not count as an observation. A
window crossing a gap is `INSUFFICIENT_WINDOW`, not a pooled measurement of disjoint time
segments. Last-frame support is limited to one nominal sample interval.

Missing/invalid samples are not replaced with zero. Velocity never bridges an invalid
original frame. Frame-count validity and temporal coverage are reported separately.

## Statuses

Stream status is `VALID_STREAM`, `INVALID_STREAM`, or `INSUFFICIENT_STREAM`. Channel status
is `MEASURED`, `NOT_MEASURED`, `CHANNEL_INVALID`, or `CHANNEL_INSUFFICIENT`. Window status
is `MEASURED` or `INSUFFICIENT_WINDOW`. Insufficient measurement evidence is not a
negative behavior result and must not map directly to failure.

## Deferred metrics and known limits

`hf`, `blink_rate`, `blink_dur_ms`, `lr_corr`, `head_speed`, `gaze_sacc`, `still_frac`,
and `onset_rate` are not implemented because their complete mathematical contracts are
not confirmed. Metrics involving channels `52..62` are blocked pending authoritative
semantics and provenance. Measurement v0.2 is a baseline only; it does not make the Nuplex
repository production-ready.

See `docs/MEASUREMENT_MATHEMATICS.md` for detailed formula and geometry notes.
