from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SessionPresence:
    intensity: float
    active_window_fraction: float
    present: bool
    n_eligible_windows: int

def session_presence(values, threshold: float, eligible=None) -> SessionPresence:
    x = np.asarray(values, dtype=float)
    mask = np.isfinite(x)
    if eligible is not None:
        e = np.asarray(eligible, dtype=bool)
        if e.shape != x.shape:
            raise ValueError("eligible mask shape mismatch")
        mask &= e
    v = x[mask]
    if len(v) == 0:
        return SessionPresence(float("nan"), float("nan"), False, 0)
    frac = float(np.mean(v > threshold))
    return SessionPresence(float(np.max(v)), frac, bool(frac > 0), int(len(v)))

def subject_weighted_prevalence(subject_sessions: dict[str, list[SessionPresence]]) -> tuple[float, float]:
    """Equal subject weighting; sessions are first aggregated within each subject."""
    subject_present = []
    subject_active_fraction = []
    for sessions in subject_sessions.values():
        usable = [s for s in sessions if s.n_eligible_windows > 0]
        if not usable:
            continue
        subject_present.append(float(any(s.present for s in usable)))
        active = [s.active_window_fraction for s in usable if np.isfinite(s.active_window_fraction)]
        if active:
            subject_active_fraction.append(float(np.mean(active)))
    if not subject_present:
        return float("nan"), float("nan")
    return float(np.mean(subject_present)), (
        float(np.mean(subject_active_fraction)) if subject_active_fraction else float("nan")
    )
