"""Versioned, serializable Measurement metric registry."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

METRIC_REGISTRY_VERSION = "0.2.0"

METRIC_REGISTRY: dict[str, Any] = {
    "version": METRIC_REGISTRY_VERSION,
    "metrics": [
        {
            "name": "std",
            "version": "0.2.0",
            "scope": "window",
            "units": "blendshape intensity",
            "output_shape": [52],
            "required_channels": list(range(52)),
            "formula": "population standard deviation across valid frames (ddof=0); each valid frame has equal weight",
            "temporal_support": "all valid frames in the window; frame-weighted, not time-weighted",
            "missing_data_policy": "use only frames valid for all required channels; do not impute missing or invalid values",
        },
        {
            "name": "range",
            "version": "0.2.0",
            "scope": "window",
            "units": "blendshape intensity",
            "output_shape": [52],
            "required_channels": list(range(52)),
            "formula": "empirical quantile(q=0.95, method='linear') - empirical quantile(q=0.05, method='linear') across valid frames; each valid frame has equal weight",
            "temporal_support": "all valid frames in the window; frame-weighted, not time-weighted",
            "missing_data_policy": "use only frames valid for all required channels; do not impute missing or invalid values",
        },
        {
            "name": "vel",
            "version": "0.2.0",
            "scope": "window",
            "units": "blendshape intensity per second",
            "output_shape": [52],
            "required_channels": list(range(52)),
            "formula": "root mean square of first differences divided by actual positive timestamp delta in seconds",
            "temporal_support": "only adjacent valid frames with positive actual dt not exceeding configured max_gap; never bridge a gap",
            "missing_data_policy": "exclude pairs with either frame invalid or dt above max_gap; do not impute missing or invalid values",
        },
    ],
}


def canonical_json(registry: Any = METRIC_REGISTRY) -> str:
    """Return deterministic canonical JSON; object key insertion order is irrelevant."""
    return json.dumps(
        registry,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def registry_sha256(registry: Any = METRIC_REGISTRY) -> str:
    """Return SHA-256 of UTF-8 canonical JSON for the given registry value."""
    return hashlib.sha256(canonical_json(registry).encode("utf-8")).hexdigest()


def load_registry_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Load the checked-in JSON manifest, defaulting to this module's sibling file."""
    manifest_path = Path(path) if path is not None else Path(__file__).with_name("metric_registry.json")
    with manifest_path.open(encoding="utf-8") as manifest_file:
        return json.load(manifest_file)


def metric_registry_manifest() -> dict[str, Any]:
    """Public API returning the checked-in registry manifest."""
    return load_registry_manifest()


def metric_registry_sha256() -> str:
    """Public API returning the canonical registry SHA-256."""
    return registry_sha256(METRIC_REGISTRY)


METRIC_REGISTRY_SHA256 = registry_sha256()
