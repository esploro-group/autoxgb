"""Tests for model registry stage validation."""

import pytest

from autoxgb.mlops.model_registry import ModelRegistry, STAGES


def make_registry(tmp_path):
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model")
    return ModelRegistry(tmp_path, "credit"), model


def test_register_rejects_prod_without_changing_state(tmp_path):
    registry, model = make_registry(tmp_path)
    original_metadata = registry.metadata.copy()

    with pytest.raises(ValueError) as error:
        registry.register_model(model, stage="prod")

    message = str(error.value)
    assert "prod" in message
    assert all(stage in message for stage in STAGES)
    assert registry.metadata == original_metadata
    assert registry.get_model(version="v1") is None
    assert not (tmp_path / "credit" / "v1").exists()
    assert registry.metadata["next_version"] == 1


def test_promote_rejects_production_without_changing_version(tmp_path):
    registry, model = make_registry(tmp_path)
    version = registry.register_model(model)
    original_metadata = registry.metadata.copy()

    with pytest.raises(ValueError) as error:
        registry.promote_model(version, "Production")

    message = str(error.value)
    assert "Production" in message
    assert all(stage in message for stage in STAGES)
    assert registry.metadata == original_metadata
    assert registry.get_model(version=version)["stage"] == "development"


@pytest.mark.parametrize("stage", STAGES)
def test_valid_registration_and_promotion_stages(tmp_path, stage):
    registry, model = make_registry(tmp_path)
    version = registry.register_model(model, stage=stage)

    assert registry.get_model(version=version)["stage"] == stage
    assert registry.promote_model(version, stage)
    assert registry.get_model(version=version)["stage"] == stage
