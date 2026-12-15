"""Integration tests for Stage 5 temporal forecasting."""

import numpy as np
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer, TemporalForecaster


class TestTemporalIntegration:
    """Test end-to-end temporal forecasting workflows."""

    @pytest.fixture
    def sales_data(self):
        """Generate synthetic sales data with trend and seasonality."""
        dates = pd.date_range(start="2023-01-01", periods=200, freq="D")
        trend = np.linspace(100, 150, 200)
        seasonal = 20 * np.sin(2 * np.pi * np.arange(200) / 7)
        noise = np.random.normal(0, 5, 200)
        sales = trend + seasonal + noise

        return pd.DataFrame({"date": dates, "sales": sales})

    def test_autoxgb_trainer_fit_temporal(self, sales_data):
        """Test AutoXGBTrainer.fit_temporal() end-to-end."""
        trainer = AutoXGBTrainer(task="forecasting")

        # Fit temporal model
        trainer.fit_temporal(
            data=sales_data, timestamp_col="date", target_col="sales", horizon=7, frequency="D"
        )

        # Verify model is fitted
        assert trainer.is_temporal is True
        assert trainer.temporal_forecaster is not None
        assert trainer.temporal_forecaster.is_fitted_ is True

        # Generate forecast
        forecast = trainer.predict_temporal(steps=7)
        assert isinstance(forecast, np.ndarray)
        assert len(forecast) == 7

    def test_autoxgb_trainer_with_intervals(self, sales_data):
        """Test forecasting with prediction intervals."""
        trainer = AutoXGBTrainer(task="forecasting")

        trainer.fit_temporal(
            data=sales_data, timestamp_col="date", target_col="sales", horizon=14, frequency="D"
        )

        # Generate forecast with intervals
        forecast = trainer.predict_temporal(steps=14, return_intervals=True)

        assert isinstance(forecast, dict)
        assert "point_forecast" in forecast
        assert "lower_bound" in forecast
        assert "upper_bound" in forecast

    def test_temporal_forecaster_direct(self, sales_data):
        """Test TemporalForecaster directly."""
        forecaster = TemporalForecaster(horizon=7, frequency="D", quantiles=[0.1, 0.9])

        forecaster.fit(data=sales_data, timestamp_col="date", target_col="sales")

        # Check fitted status
        assert forecaster.is_fitted_ is True
        assert forecaster.model_point is not None

        # Get feature importance
        importance = forecaster.get_feature_importance()
        assert isinstance(importance, pd.DataFrame)
        assert "feature" in importance.columns
        assert "importance" in importance.columns
        assert len(importance) > 0

    def test_temporal_with_exogenous_variables(self, sales_data):
        """Test forecasting with exogenous variables."""
        # Add exogenous variables
        sales_data_exog = sales_data.copy()
        sales_data_exog["marketing_spend"] = np.random.uniform(1000, 5000, 200)
        sales_data_exog["is_promo"] = (np.random.random(200) > 0.8).astype(int)

        forecaster = TemporalForecaster(horizon=7, frequency="D", use_exog=True)

        forecaster.fit(
            data=sales_data_exog,
            timestamp_col="date",
            target_col="sales",
            exog_cols=["marketing_spend", "is_promo"],
        )

        assert forecaster.is_fitted_ is True
        assert "marketing_spend" in forecaster.exog_cols_
        assert "is_promo" in forecaster.exog_cols_

    def test_save_load_temporal_model(self, sales_data, tmp_path):
        """Test saving and loading temporal models."""
        trainer = AutoXGBTrainer(task="forecasting")

        trainer.fit_temporal(
            data=sales_data, timestamp_col="date", target_col="sales", horizon=7, frequency="D"
        )

        # Save model
        model_path = tmp_path / "temporal_model.pkl"
        trainer.save(model_path)

        # Load model
        loaded_trainer = AutoXGBTrainer.load(model_path)

        # Verify loaded model
        assert loaded_trainer.is_temporal is True
        assert loaded_trainer.task == "forecasting"
        assert loaded_trainer.temporal_forecaster is not None
        assert loaded_trainer.manifest == trainer.manifest
        assert len(loaded_trainer.manifest["data_sha256"]) == 64

        # Test prediction works
        forecast = loaded_trainer.predict_temporal(steps=7)
        assert len(forecast) == 7

    def test_monthly_frequency(self):
        """Test forecasting with monthly frequency."""
        # Generate monthly data
        dates = pd.date_range(start="2020-01-01", periods=36, freq="ME")  # Month End
        trend = np.linspace(1000, 1500, 36)
        seasonal = 200 * np.sin(2 * np.pi * np.arange(36) / 12)
        revenue = trend + seasonal + np.random.normal(0, 50, 36)

        monthly_data = pd.DataFrame({"month": dates, "revenue": revenue})

        forecaster = TemporalForecaster(horizon=6, frequency="M")

        forecaster.fit(data=monthly_data, timestamp_col="month", target_col="revenue")

        forecast = forecaster.predict(steps=6)
        assert len(forecast) == 6

    def test_hourly_frequency(self):
        """Test forecasting with hourly frequency."""
        # Generate hourly data (one week)
        dates = pd.date_range(start="2023-01-01", periods=168, freq="H")

        # Daily pattern
        hour_of_day = dates.hour
        daily_pattern = 100 + 50 * np.sin(2 * np.pi * hour_of_day / 24)

        # Weekly pattern
        day_of_week = dates.dayofweek
        weekly_pattern = 20 * (day_of_week < 5)  # Weekday boost

        traffic = daily_pattern + weekly_pattern + np.random.normal(0, 10, 168)

        hourly_data = pd.DataFrame({"timestamp": dates, "traffic": traffic})

        forecaster = TemporalForecaster(horizon=24, frequency="H")

        forecaster.fit(data=hourly_data, timestamp_col="timestamp", target_col="traffic")

        forecast = forecaster.predict(steps=24)
        assert len(forecast) == 24

    def test_feature_importance_makes_sense(self, sales_data):
        """Test that feature importance values are reasonable."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=sales_data, timestamp_col="date", target_col="sales")

        importance = forecaster.get_feature_importance()

        # Check importance is sorted descending
        assert importance["importance"].is_monotonic_decreasing

        # Check all importances are non-negative
        assert (importance["importance"] >= 0).all()

        # Check lag features are among top features (for time-series data)
        top_features = importance["feature"].head(10).tolist()
        lag_features = [f for f in top_features if "lag" in f]
        assert len(lag_features) > 0, "Lag features should be important for time-series"

    def test_trainer_task_detection(self, sales_data):
        """Test that task is set correctly for temporal forecasting."""
        trainer = AutoXGBTrainer(task="forecasting")

        trainer.fit_temporal(
            data=sales_data, timestamp_col="date", target_col="sales", horizon=7, frequency="D"
        )

        assert trainer.task == "forecasting"
        assert trainer.is_temporal is True

    def test_multiple_forecasts_consistent(self, sales_data):
        """Test that multiple forecast calls give consistent results."""
        forecaster = TemporalForecaster(
            horizon=7, frequency="D", n_estimators=10  # Small for speed
        )

        forecaster.fit(data=sales_data, timestamp_col="date", target_col="sales")

        # Generate two forecasts
        forecast1 = forecaster.predict(steps=7)
        forecast2 = forecaster.predict(steps=7)

        # Should be identical (same model, same settings)
        np.testing.assert_array_equal(forecast1, forecast2)

    def test_short_time_series(self):
        """Test handling of short time-series (edge case)."""
        # Very short series
        dates = pd.date_range(start="2023-01-01", periods=30, freq="D")
        values = np.random.normal(100, 10, 30)

        short_data = pd.DataFrame({"date": dates, "value": values})

        forecaster = TemporalForecaster(horizon=5, frequency="D")

        # Should work but with limited features
        forecaster.fit(data=short_data, timestamp_col="date", target_col="value")

        forecast = forecaster.predict(steps=5)
        assert len(forecast) == 5
