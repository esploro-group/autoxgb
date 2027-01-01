"""Regression coverage for case-insensitive worker input and output formats."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from autoxgb.workers import tasks


@pytest.fixture
def frame():
    return pd.DataFrame({"a": [1, 2], "b": [3, 4]})


@pytest.mark.parametrize("suffix", [".csv", ".CSV", ".parquet", ".Parquet"])
def test_analyze_dataset_accepts_mixed_case_extension(tmp_path, frame, suffix):
    path = tmp_path / f"data{suffix}"
    if suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        pytest.importorskip("pyarrow")
        frame.to_parquet(path, index=False)

    result = tasks.analyze_dataset_task(1, str(path))

    assert result["status"] == "completed"
    assert result["analysis"] == {"n_rows": 2, "n_columns": 2}


@pytest.mark.parametrize("suffix", [".CSV", ".PaRQuEt"])
@pytest.mark.parametrize("mixed_input", [False, True])
def test_batch_predict_accepts_mixed_case_input_and_output(
    tmp_path, monkeypatch, frame, suffix, mixed_input
):
    input_suffix = suffix if mixed_input else suffix.lower()
    input_path = tmp_path / f"in{input_suffix}"
    output_path = tmp_path / f"out{suffix}"
    if suffix.lower() == ".csv":
        frame.to_csv(input_path, index=False)
        read = pd.read_csv
    else:
        pytest.importorskip("pyarrow")
        frame.to_parquet(input_path, index=False)
        read = pd.read_parquet

    trainer = Mock()
    trainer.predict.return_value = [0, 1]
    monkeypatch.setattr(tasks.AutoXGBTrainer, "load", Mock(return_value=trainer))

    result = tasks.batch_predict_task(1, "unused.pkl", str(input_path), str(output_path))

    assert result["num_predictions"] == 2
    assert result["output_path"] == str(output_path)
    pd.testing.assert_frame_equal(read(output_path), frame.assign(prediction=[0, 1]))


def test_analyze_dataset_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "data.txt"
    with pytest.raises(ValueError, match="Unsupported file format:"):
        tasks.analyze_dataset_task(1, str(path))


def test_batch_predict_rejects_unsupported_output_extension(tmp_path, monkeypatch, frame):
    input_path = tmp_path / "in.csv"
    output_path = tmp_path / "out.txt"
    frame.to_csv(input_path, index=False)
    trainer = Mock()
    trainer.predict.return_value = [0, 1]
    monkeypatch.setattr(tasks.AutoXGBTrainer, "load", Mock(return_value=trainer))

    with pytest.raises(ValueError, match="Unsupported file format:"):
        tasks.batch_predict_task(1, "unused.pkl", str(input_path), str(output_path))
    assert not output_path.exists()


def test_train_model_task_auto_detects_decimal_target_as_regression(tmp_path):
    levels = np.round(np.linspace(1.25, 29.75, 15), 2)
    n_rows = 120
    df = pd.DataFrame(
        {
            "f1": np.arange(n_rows, dtype=float) % 13 + 0.5,
            "f2": np.arange(n_rows, dtype=float) * 0.25,
            "target": np.tile(levels, n_rows // len(levels)),
        }
    )
    csv_path = tmp_path / "decimals.csv"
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


def test_train_model_task_auto_detects_twenty_integer_classes_as_classification(tmp_path):
    n_rows = 200
    df = pd.DataFrame(
        {
            "f1": np.arange(n_rows, dtype=float) % 17,
            "f2": (np.arange(n_rows, dtype=float) * 3) % 19,
            "target": np.arange(n_rows) % 20,
        }
    )
    csv_path = tmp_path / "classes.csv"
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
