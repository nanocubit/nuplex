# Measurement v0.2 release notes

## Included baseline

- Fixed structural input envelope `[T, 63]`, with metric calculations limited to channels
  `0..51`.
- Versioned metric registry `0.2.0` with `std`, `range`, and `vel` only.
- Population standard deviation, linearly interpolated empirical `P95-P05`, and RMS of
  finite-difference velocity using actual timestamps.
- Half-open windows, gap-aware temporal support, separate stream/channel/window statuses,
  duplicate timestamp policy, and provenance including registry digest.
- Independent numeric fixtures, unit regressions, and Hypothesis property tests.

## Limitations

Frame statistics have equal frame weights and are not duration-weighted. No missing value
is imputed or converted to zero. The final sample support is bounded to one nominal sample
interval. Window and temporal policies are baseline contracts and should be validated
against authoritative producer data before being used for high-stakes interpretation.

## Not implemented or blocked

The metrics `hf`, `blink_rate`, `blink_dur_ms`, `lr_corr`, `head_speed`, `gaze_sacc`,
`still_frac`, and `onset_rate` are not in the active registry. Their full mathematical
contracts are not confirmed. Physical interpretation of channels `52..62` is blocked by
missing authoritative schema semantics. This release does not make Nuplex as a whole, nor
Measurement for production decision-making, production-ready.
