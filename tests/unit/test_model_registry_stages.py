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


@pytest.mark.parametrize("stage", ["Production", ""])
def test_list_versions_rejects_invalid_stage(tmp_path, stage):
    registry, model = make_registry(tmp_path)
    registry.register_model(model, stage="production")

    with pytest.raises(ValueError) as error:
        registry.list_versions(stage=stage)

    message = str(error.value)
    assert repr(stage) in message
    assert all(allowed in message for allowed in STAGES)


def test_list_versions_filters_by_valid_stage(tmp_path):
    registry, model = make_registry(tmp_path)
    dev_version = registry.register_model(model, stage="development")
    prod_version = registry.register_model(model, stage="production")

    prod_df = registry.list_versions(stage="production")
    assert prod_df["version"].tolist() == [prod_version]
    assert prod_df["stage"].tolist() == ["production"]

    all_df = registry.list_versions()
    assert all_df["version"].tolist() == [dev_version, prod_version]
