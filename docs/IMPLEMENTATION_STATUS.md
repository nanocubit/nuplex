# Implementation status - v0.2 baseline

| Area | Status | Notes |
|---|---|---|
| Measurement input envelope and validation | Implemented baseline | Structural `[T, 63]`, timestamp checks, availability, confidence and duplicate policy |
| Measurement metrics | Implemented with limitations | `std`, `range`, `vel`; channels `0..51`; equal-frame statistics; no duration weighting |
| Measurement window geometry | Implemented with limitations | Half-open intervals, nominal final-sample support, gap rejection; requires continued fixture validation |
| Metric registry | Implemented baseline | Version `0.2.0`, canonical JSON digest, only three active metrics |
| Unknown channels `52..62` | Blocked | No physical interpretation without authoritative schema/provenance |
| `hf`, `blink_rate`, `blink_dur_ms`, `lr_corr`, `head_speed`, `gaze_sacc`, `still_frac`, `onset_rate` | Not implemented / blocked | No complete confirmed mathematical contract |
| Reference aggregation | Implemented baseline | Not thereby validated for production |
| Calibration | Partial | Subject-disjoint split/bootstrap primitives; no validated calibrated band fitter |
| Evaluation | Partial | Result and gate semantics only; end-to-end evidence incomplete |
| Backbone, codec, realtime integration | Interface / incomplete | No claim of production readiness |
| Training pipeline | Blocked | Requires confirmed data/model/checkpoint contracts |

## Test status

Unit and property tests are checked in. Hypothesis is a dev dependency and property tests
are imported directly; missing Hypothesis must cause collection failure rather than a
successful skip. Full project test execution must be confirmed by CI or a local test run.

## Release gate

Do not describe all Nuplex as production-ready. Measurement v0.2 is a limited baseline.
Production readiness requires authoritative schemas, independent validation datasets,
subject-disjoint calibration, tested model and runtime integration, and operational review.
