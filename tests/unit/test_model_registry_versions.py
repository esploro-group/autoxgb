"""Regression tests for model registry version allocation."""

import json
from pathlib import Path

import pytest

from autoxgb.mlops.model_registry import ModelRegistry


@pytest.mark.parametrize("deleted", ["v2", "v3"])
def test_registration_after_deletion_preserves_versions(tmp_path, deleted):
    registry = ModelRegistry(tmp_path, "credit")
    model = tmp_path / "model.pkl"
    for version in ("v1", "v2", "v3"):
        model.write_bytes(version.encode())
        assert registry.register_model(model) == version

    assert registry.delete_version(deleted)
    registry = ModelRegistry(tmp_path, "credit")
    model.write_bytes(b"replacement")
    new_version = registry.register_model(model)

    for version in {"v1", "v2", "v3"} - {deleted}:
        record = registry.get_model(version=version)
        assert Path(record["model_path"]).read_bytes() == version.encode()
    assert new_version == "v4"
    assert registry.get_model(version=deleted) is None


def test_legacy_registry_uses_highest_version_before_deletion(tmp_path):
    registry = ModelRegistry(tmp_path, "credit")
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model")
    for _ in range(10):
        registry.register_model(model)
    assert registry.delete_version("v2")

    # Older registries stored the versions but no counter.
    metadata = json.loads(registry.metadata_file.read_text())
    metadata.pop("next_version", None)
    registry.metadata_file.write_text(json.dumps(metadata))

    registry = ModelRegistry(tmp_path, "credit")
    assert registry.delete_version("v10")
    registry = ModelRegistry(tmp_path, "credit")
    assert registry.register_model(model) == "v11"
