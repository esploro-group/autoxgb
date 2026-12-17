"""Forecasting through the FastWorker training task."""

import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer
from autoxgb.workers.tasks import train_model_task


@pytest.mark.parametrize(
    "options, horizon, frequency",
    [({}, 7, "D"), ({"horizon": 3, "frequency": "H"}, 3, "H")],
)
def test_worker_saves_forecast_settings(
    tmp_path, sample_timeseries_data, options, horizon, frequency
):
    data = sample_timeseries_data
    data["date"] = pd.date_range("2023-01-01", periods=len(data), freq=frequency.lower())
    path = tmp_path / "series.csv"
    data.to_csv(path, index=False)

    result = train_model_task(
        experiment_id=1,
        dataset_path=str(path),
        target_column="target",
        task_type="forecasting",
        timestamp_column="date",
        n_trials=1,
        output_dir=str(tmp_path),
        **options,
    )

    trainer = AutoXGBTrainer.load(result["model_path"])
    forecaster = trainer.temporal_forecaster
    assert forecaster is not None
    assert forecaster.horizon == horizon
    assert forecaster.frequency == frequency
    forecast = trainer.predict_temporal(steps=horizon, return_intervals=True)
    assert len(forecast["point_forecast"]) == horizon
    assert forecast["timestamps"][0] > data["date"].max()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"task_type": "forecasting"}, "timestamp_column"),
        ({"task_type": "forecasting", "timestamp_column": "missing"}, "missing"),
        ({"task_type": "forecasting", "timestamp_column": "target"}, "timestamp_column"),
        ({"task_type": "forecasting", "timestamp_column": "date", "horizon": 0}, "horizon"),
        ({"horizon": 3}, "forecasting"),
        ({"task_type": "regression", "frequency": "H"}, "forecasting"),
    ],
)
def test_worker_rejects_incompatible_forecast_options(
    tmp_path, sample_timeseries_data, options, message
):
    path = tmp_path / "series.csv"
    sample_timeseries_data.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        train_model_task(1, str(path), "target", n_trials=1, output_dir=str(tmp_path), **options)
