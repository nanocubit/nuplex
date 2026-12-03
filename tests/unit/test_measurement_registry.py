import copy
import json

from eval.measurement.registry import (
    METRIC_REGISTRY,
    METRIC_REGISTRY_SHA256,
    METRIC_REGISTRY_VERSION,
    canonical_json,
    load_registry_manifest,
    registry_sha256,
)


def test_python_registry_and_json_manifest_are_semantically_identical():
    assert load_registry_manifest() == METRIC_REGISTRY
    assert METRIC_REGISTRY["version"] == METRIC_REGISTRY_VERSION == "0.2.0"


def test_canonical_hash_is_independent_of_mapping_key_order():
    reversed_registry = {
        key: copy.deepcopy(value)
        for key, value in reversed(list(METRIC_REGISTRY.items()))
    }
    assert canonical_json(reversed_registry) == canonical_json(METRIC_REGISTRY)
    assert registry_sha256(reversed_registry) == METRIC_REGISTRY_SHA256


def test_registry_hash_reproduces_across_repeated_runs():
    first = registry_sha256(load_registry_manifest())
    second = registry_sha256(json.loads(canonical_json(METRIC_REGISTRY)))
    assert first == second == METRIC_REGISTRY_SHA256


def test_active_registry_contains_only_contractually_defined_metrics():
    metrics = METRIC_REGISTRY["metrics"]
    names = {metric["name"] for metric in metrics}
    assert names == {"std", "range", "vel"}
    for metric in metrics:
        assert set(metric) == {
            "name",
            "version",
            "scope",
            "units",
            "output_shape",
            "required_channels",
            "formula",
            "temporal_support",
            "missing_data_policy",
        }
        assert metric["output_shape"] == [52]
        assert metric["required_channels"] == list(range(52))
        assert all(0 <= channel <= 51 for channel in metric["required_channels"])
