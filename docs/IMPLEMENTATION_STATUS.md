# Implementation status — v0.2 baseline

| Area | Status | Notes |
|---|---|---|
| Face stream validation | Implemented baseline | Timestamp monotonicity, duplicate handling, finite/range checks |
| Window metrics | Partial | `std`, `range`, timestamp-aware `vel` on channels 0–51 |
| Head pose / translation | Blocked | Authoritative channel semantics and coordinate frame required |
| Gaze | Blocked | Authoritative channel semantics required |
| HF spectral metric | Blocked | Sampling/resampling, spectral estimator and gap policy need full contract |
| Blink metrics | Blocked | Event pairing, boundary handling and event duration contract require validation |
| Reference aggregation | Implemented baseline | Equal subject weighting primitive |
| Calibration | Partial | Subject-disjoint split and bootstrap primitives; no calibrated band fitter |
| Evaluation | Partial | Status/gate semantics, trace ordering, KM quantiles |
| Backbone integration | Interface only | Must load and call a real pretrained causal decoder |
| Face/audio generation | Interfaces only | No random or placeholder model presented as functional |
| Realtime / LiveKit | Interface only | No claim of production readiness |
| Training pipeline | Blocked | Dataset/model/checkpoint contracts required |

## Release gate

Do not tag v0.2 as production-ready until:
1. Authoritative FaceContract source and hash are checked in.
2. Metric algorithms are fully specified and independently tested.
3. Calibration is evaluated on subject-disjoint validation and final test sets.
4. Backbone, Mimi, face codec and runtime integration are implemented and tested.
