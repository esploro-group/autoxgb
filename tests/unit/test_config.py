"""Validation and file loading for the AutoXGBoost configuration."""

import pytest
from pydantic import ValidationError

from autoxgb.utils.config import Config


def test_config_defaults_are_valid():
    config = Config()

    assert config.default_n_trials == 100
    assert config.default_test_size == 0.2
    assert config.early_stopping_rounds == 50


@pytest.mark.parametrize(
    "kwargs",
    [
        {"default_test_size": 0},
        {"default_test_size": 1},
        {"default_test_size": 1.5},
        {"default_n_trials": 0},
        {"default_n_trials": -3},
        {"early_stopping_rounds": 0},
    ],
)
def test_config_rejects_out_of_range_values(kwargs):
    with pytest.raises(ValidationError):
        Config(**kwargs)


def test_config_rejects_out_of_range_environment_value(monkeypatch):
    monkeypatch.setenv("AUTOXGB_DEFAULT_TEST_SIZE", "20")

    with pytest.raises(ValidationError):
        Config()


@pytest.mark.parametrize(
    ("name", "content", "type_name"),
    [
        ("list.json", "[]", "list"),
        ("list.yaml", "- 1", "list"),
        ("empty-list.yaml", "[]", "list"),
        ("flag.yaml", "false", "bool"),
        ("number.json", "0", "int"),
    ],
)
def test_config_file_rejects_non_mapping_settings(tmp_path, name, content, type_name):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=rf"{name}.*must contain a mapping.*got {type_name}"):
        Config.from_file(path)


@pytest.mark.parametrize(("name", "content"), [("empty.yaml", ""), ("null.json", "null")])
def test_config_file_without_settings_uses_defaults(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    assert Config.from_file(path) == Config()


@pytest.mark.parametrize("file_format", ["json", "yaml"])
def test_config_file_round_trip(tmp_path, file_format):
    path = tmp_path / f"config.{file_format}"
    config = Config(default_n_trials=12, output_dir=tmp_path / "output", verbose=False)

    config.save(path, file_format)

    assert Config.from_file(path) == config


@pytest.mark.parametrize(
    ("name", "starts_with_brace"),
    [("config.yaml", False), ("config.yml", False), ("config.json", True)],
)
def test_config_save_picks_format_from_suffix(tmp_path, name, starts_with_brace):
    path = tmp_path / name
    config = Config(default_n_trials=12, output_dir=tmp_path / "output", verbose=False)

    config.save(path)

    assert path.read_text(encoding="utf-8").lstrip().startswith("{") is starts_with_brace
    assert Config.from_file(path) == config


def test_config_save_accepts_yml_format_name(tmp_path):
    path = tmp_path / "config.yaml"
    config = Config(default_n_trials=12, output_dir=tmp_path / "output", verbose=False)

    config.save(path, "yml")

    assert not path.read_text(encoding="utf-8").lstrip().startswith("{")
    assert Config.from_file(path) == config


def test_config_save_rejects_unsupported_suffix(tmp_path):
    with pytest.raises(ValueError, match="Unsupported config file format: .toml"):
        Config().save(tmp_path / "config.toml")


def test_config_file_preserves_settings_validation(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_text('{"default_n_trials": 0}', encoding="utf-8")

    with pytest.raises(ValidationError, match="default_n_trials"):
        Config.from_file(path)


def test_config_file_rejects_unsupported_suffix(tmp_path):
    path = tmp_path / "config.toml"
    path.touch()

    with pytest.raises(ValueError, match="Unsupported config file format: .toml"):
        Config.from_file(path)


def test_config_file_requires_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.json"):
        Config.from_file(tmp_path / "missing.json")
