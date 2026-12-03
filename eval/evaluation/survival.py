from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class StopLatencySummary:
    n: int
    eligible: int
    events: int
    censored: int
    event_fraction: float
    p50: float | None
    p90: float | None
    negative_or_invalid: int

def kaplan_meier_quantile(times: np.ndarray, events: np.ndarray, q: float) -> float | None:
    """Return event-time quantile q using KM; None if survival never reaches 1-q."""
    if not 0 < q < 1:
        raise ValueError("q must be in (0,1)")
    if len(times) == 0:
        return None
    order = np.argsort(times, kind="stable")
    t, e = times[order], events[order].astype(bool)
    at_risk = len(t)
    survival = 1.0
    i = 0
    target = 1.0 - q
    while i < len(t):
        current = t[i]
        j = i
        while j < len(t) and t[j] == current:
            j += 1
        d = int(np.sum(e[i:j]))
        c = (j - i) - d
        if d:
            survival *= (1.0 - d / at_risk)
            if survival <= target:
                return float(current)
        at_risk -= (d + c)
        i = j
    return None

def summarize_stop_latency(latencies_s, observed, eligible=None) -> StopLatencySummary:
    raw = np.asarray(latencies_s, dtype=float)
    obs = np.asarray(observed, dtype=bool)
    elig = np.ones(raw.shape, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if raw.ndim != 1 or obs.shape != raw.shape or elig.shape != raw.shape:
        raise ValueError("latencies, observed and eligible must be matching 1D arrays")
    selected = elig
    invalid = selected & (~np.isfinite(raw) | (raw < 0))
    keep = selected & ~invalid
    t, e = raw[keep], obs[keep]
    return StopLatencySummary(
        n=int(len(raw)), eligible=int(selected.sum()), events=int(e.sum()),
        censored=int((~e).sum()),
        event_fraction=float(e.mean()) if len(e) else 0.0,
        p50=kaplan_meier_quantile(t, e, 0.5),
        p90=kaplan_meier_quantile(t, e, 0.9),
        negative_or_invalid=int(invalid.sum()),
    )
