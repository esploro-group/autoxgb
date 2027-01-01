"""Regression tests for consistent task='auto' detection in worker tasks (#726)."""

import numpy as np
import pandas as pd

from autoxgb.workers import tasks


def test_train_model_task_auto_detects_decimal_target_as_regression(tmp_path):
    rng = np.random.default_rng(0)
    levels = np.round(np.linspace(1.25, 29.75, 15), 2)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=150),
            "x2": rng.normal(size=150),
            "target": rng.choice(levels, size=150),
        }
    )
    csv_path = tmp_path / "decimal_target.csv"
    df.to_csv(csv_path, index=False)

    result = tasks.train_model_task(
        1,
        str(csv_path),
        "target",
        task_type="auto",
        n_trials=1,
        output_dir=str(tmp_path / "models"),
    )

    assert result["task"] == "regression"


def test_train_model_task_auto_detects_20_integer_classes_as_classification(tmp_path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=200),
            "x2": rng.normal(size=200),
            "target": np.repeat(np.arange(20), 10),
        }
    )
    csv_path = tmp_path / "twenty_classes.csv"
    df.to_csv(csv_path, index=False)

    result = tasks.train_model_task(
        2,
        str(csv_path),
        "target",
        task_type="auto",
        n_trials=1,
        output_dir=str(tmp_path / "models"),
    )

    assert result["task"] == "classification"
