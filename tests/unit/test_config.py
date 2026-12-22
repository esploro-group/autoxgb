"""Validation bounds for the AutoXGBoost configuration."""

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
