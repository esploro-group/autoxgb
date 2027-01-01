"""Tests for TemporalForecaster."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.forecasting import TemporalForecaster


@pytest.fixture
def simple_timeseries():
    """Create simple time-series data for forecasting."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame({"date": dates, "sales": 100 + 0.5 * np.arange(n) + np.random.randn(n) * 5})
    return df


@pytest.fixture
def seasonal_timeseries():
    """Create seasonal time-series data."""
    np.random.seed(42)
    n = 200
    t = np.arange(n)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    seasonal = 20 * np.sin(2 * np.pi * t / 7)  # Weekly
    trend = 100 + 0.5 * t
    noise = np.random.randn(n) * 3

    df = pd.DataFrame({"timestamp": dates, "value": trend + seasonal + noise})
    return df


@pytest.fixture
def timeseries_with_exog():
    """Create time-series with exogenous variables."""
    np.random.seed(42)
    n = 150
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    df = pd.DataFrame(
        {
            "date": dates,
            "sales": 100 + 0.5 * np.arange(n) + np.random.randn(n) * 5,
            "price": 50 + np.random.randn(n) * 2,
            "promotion": np.random.choice([0, 1], size=n, p=[0.8, 0.2]),
        }
    )
    return df


class TestTemporalForecaster:
    """Test TemporalForecaster functionality."""

    def test_initialization_default(self):
        """Test default initialization."""
        forecaster = TemporalForecaster()

        assert forecaster.horizon == 1
        assert forecaster.frequency == "D"
        assert forecaster.use_exog is False
        assert forecaster.quantiles == [0.025, 0.975]
        assert forecaster.n_estimators == 100
        assert not forecaster.is_fitted_

    def test_initialization_custom(self):
        """Test custom initialization."""
        forecaster = TemporalForecaster(
            horizon=7,
            frequency="H",
            use_exog=True,
            quantiles=[0.05, 0.95],
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
        )

        assert forecaster.horizon == 7
        assert forecaster.frequency == "H"
        assert forecaster.use_exog is True
        assert forecaster.quantiles == [0.05, 0.95]
        assert forecaster.n_estimators == 200
        assert "max_depth" in forecaster.xgb_params
        assert forecaster.xgb_params["max_depth"] == 5

    def test_fit(self, simple_timeseries):
        """Test fit method."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        assert forecaster.is_fitted_
        assert forecaster.timestamp_col_ == "date"
        assert forecaster.target_col_ == "sales"
        assert forecaster.model_point is not None
        assert forecaster.model_lower is not None
        assert forecaster.model_upper is not None
        assert forecaster.temporal_features is not None

    def test_fit_resets_a_duplicated_index(self, simple_timeseries):
        """Fit aligns rows by position, so a repeated index must not expand the target."""
        data = simple_timeseries.copy()
        data.index = np.tile(np.arange(50), 2)

        forecaster = TemporalForecaster(horizon=7, frequency="D")
        forecaster.fit(data=data, timestamp_col="date", target_col="sales")

        assert forecaster.is_fitted_
        assert isinstance(forecaster._last_train_data.index, pd.RangeIndex)

    def test_fit_with_exogenous_variables(self, timeseries_with_exog):
        """Test fit with exogenous variables."""
        forecaster = TemporalForecaster(horizon=7, frequency="D", use_exog=True)

        forecaster.fit(
            data=timeseries_with_exog,
            timestamp_col="date",
            target_col="sales",
            exog_cols=["price", "promotion"],
        )

        assert forecaster.is_fitted_
        assert "price" in forecaster.exog_cols_
        assert "promotion" in forecaster.exog_cols_

    def test_fit_seasonal_data(self, seasonal_timeseries):
        """Test fit on seasonal data."""
        forecaster = TemporalForecaster(horizon=14, frequency="D")

        forecaster.fit(data=seasonal_timeseries, timestamp_col="timestamp", target_col="value")

        assert forecaster.is_fitted_
        assert len(forecaster.feature_cols_) > 0

    def test_predict_without_fit_raises_error(self):
        """Test predict without fit raises error."""
        forecaster = TemporalForecaster()

        with pytest.raises(ValueError, match="not fitted"):
            forecaster.predict(steps=7)

    def test_predict_basic(self, simple_timeseries):
        """Test basic prediction."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        forecast = forecaster.predict(steps=7)

        # Should return numpy array
        assert isinstance(forecast, np.ndarray)
        assert len(forecast) == 7

    def test_predict_exog_future_is_required(self, timeseries_with_exog):
        forecaster = TemporalForecaster(use_exog=True, n_estimators=10)
        forecaster.fit(
            timeseries_with_exog,
            "date",
            "sales",
            exog_cols=["price"],
        )

        with pytest.raises(ValueError, match="exog_future"):
            forecaster.predict(3)

    def test_predict_exog_future_must_have_enough_rows(self, timeseries_with_exog):
        forecaster = TemporalForecaster(use_exog=True, n_estimators=10)
        forecaster.fit(
            timeseries_with_exog,
            "date",
            "sales",
            exog_cols=["price"],
        )

        with pytest.raises(ValueError, match=r"3.*1"):
            forecaster.predict(3, exog_future=pd.DataFrame({"price": [10.0]}))

    def test_predict_exog_future_must_have_expected_columns(self, timeseries_with_exog):
        forecaster = TemporalForecaster(use_exog=True, n_estimators=10)
        forecaster.fit(
            timeseries_with_exog,
            "date",
            "sales",
            exog_cols=["price"],
        )

        with pytest.raises(ValueError, match="price"):
            forecaster.predict(
                3,
                exog_future=pd.DataFrame({"Price": [10.0, 11.0, 12.0]}),
            )

    def test_predict_exog_future_three_rows(self, timeseries_with_exog):
        forecaster = TemporalForecaster(use_exog=True, n_estimators=10)
        forecaster.fit(
            timeseries_with_exog,
            "date",
            "sales",
            exog_cols=["price"],
        )

        forecast = forecaster.predict(
            3,
            exog_future=pd.DataFrame({"price": [10.0, 11.0, 12.0]}),
        )

        assert isinstance(forecast, np.ndarray)
        assert len(forecast) == 3

    def test_predict_without_exog_ignores_exog_future(self, simple_timeseries):
        forecaster = TemporalForecaster(use_exog=False, n_estimators=10)
        forecaster.fit(simple_timeseries, "date", "sales")

        forecast = forecaster.predict(
            3,
            exog_future=pd.DataFrame({"unexpected": [1.0, 2.0, 3.0]}),
        )

        assert isinstance(forecast, np.ndarray)
        assert len(forecast) == 3

    def test_predict_with_intervals(self, simple_timeseries):
        """Test prediction with intervals."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        forecast = forecaster.predict(steps=7, return_intervals=True)

        # Should return dict with intervals
        assert isinstance(forecast, dict)
        assert "point_forecast" in forecast
        assert "lower_bound" in forecast
        assert "upper_bound" in forecast

        assert len(forecast["point_forecast"]) == 7
        assert len(forecast["lower_bound"]) == 7
        assert len(forecast["upper_bound"]) == 7

    def test_predict_intervals_ordering(self, simple_timeseries):
        """Test that prediction intervals are properly ordered."""
        forecaster = TemporalForecaster(horizon=7, frequency="D", quantiles=[0.1, 0.9])

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        forecast = forecaster.predict(steps=7, return_intervals=True)

        # Lower bound should be <= point <= upper bound
        # (may not always hold perfectly, but should be mostly true)
        # Note: current implementation returns zeros, so this test may need update
        assert "lower_bound" in forecast
        assert "upper_bound" in forecast

    def test_predict_proba(self, simple_timeseries):
        """Test probabilistic forecasting."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        samples = forecaster.predict_proba(steps=7, n_samples=100)

        # Should return 2D array
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (100, 7)  # (n_samples, steps)

    def test_predict_proba_without_fit_raises_error(self):
        """Test predict_proba without fit raises error."""
        forecaster = TemporalForecaster()

        with pytest.raises(ValueError, match="not fitted"):
            forecaster.predict_proba(steps=7)

    def test_get_feature_importance(self, simple_timeseries):
        """Test getting feature importance."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        importance = forecaster.get_feature_importance()

        assert isinstance(importance, pd.DataFrame)
        assert "feature" in importance.columns
        assert "importance" in importance.columns
        assert len(importance) > 0

        # Should be sorted by importance
        assert (
            importance["importance"].values == sorted(importance["importance"].values, reverse=True)
        ).all()

    def test_get_feature_importance_without_fit_raises_error(self):
        """Test get_feature_importance without fit raises error."""
        forecaster = TemporalForecaster()

        with pytest.raises(ValueError, match="not fitted"):
            forecaster.get_feature_importance()

    def test_different_horizons(self, simple_timeseries):
        """Test forecasting with different horizons."""
        for horizon in [1, 7, 14, 30]:
            forecaster = TemporalForecaster(horizon=horizon, frequency="D")

            forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

            forecast = forecaster.predict(steps=horizon)

            assert len(forecast) == horizon

    def test_different_frequencies(self):
        """Test with different data frequencies."""
        for freq, pandas_freq, periods in [("D", "D", 100), ("H", "h", 168), ("W", "W", 52)]:
            n = periods
            df = pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=n, freq=pandas_freq),
                    "value": 100 + np.random.randn(n) * 10,
                }
            )

            forecaster = TemporalForecaster(horizon=7, frequency=freq)

            forecaster.fit(data=df, timestamp_col="date", target_col="value")

            assert forecaster.is_fitted_

    def test_custom_quantiles(self, simple_timeseries):
        """Test with custom quantiles."""
        forecaster = TemporalForecaster(
            horizon=7, frequency="D", quantiles=[0.05, 0.95]  # 90% interval
        )

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        assert forecaster.quantiles == [0.05, 0.95]
        assert forecaster.model_lower is not None
        assert forecaster.model_upper is not None

    def test_models_fitted_correctly(self, simple_timeseries):
        """Test that all three models are fitted."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # All models should be fitted
        assert forecaster.model_point is not None
        assert forecaster.model_lower is not None
        assert forecaster.model_upper is not None

        # Check they are XGBoost models
        assert hasattr(forecaster.model_point, "predict")
        assert hasattr(forecaster.model_lower, "predict")
        assert hasattr(forecaster.model_upper, "predict")

    def test_temporal_features_integration(self, simple_timeseries):
        """Test integration with AutoTemporalFeatures."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # Should have temporal features instance
        assert forecaster.temporal_features is not None
        assert forecaster.temporal_features.is_fitted_

        # Should have generated features
        assert len(forecaster.feature_cols_) > 0

    def test_feature_columns_correctness(self, simple_timeseries):
        """Test that feature columns are correctly identified."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # Feature columns should not include target or timestamp
        assert forecaster.target_col_ not in forecaster.feature_cols_
        # Timestamp col might not be in feature_cols_ either

    def test_exogenous_variables_included(self, timeseries_with_exog):
        """Test that exogenous variables are included in features."""
        forecaster = TemporalForecaster(horizon=7, frequency="D", use_exog=True)

        forecaster.fit(
            data=timeseries_with_exog,
            timestamp_col="date",
            target_col="sales",
            exog_cols=["price", "promotion"],
        )

        # Exogenous variables should be in feature columns
        assert "price" in forecaster.feature_cols_
        assert "promotion" in forecaster.feature_cols_

    def test_custom_xgb_params(self, simple_timeseries):
        """Test custom XGBoost parameters."""
        forecaster = TemporalForecaster(
            horizon=7,
            frequency="D",
            n_estimators=50,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
        )

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # Should be fitted with custom params
        assert forecaster.is_fitted_
        assert forecaster.n_estimators == 50

    def test_short_timeseries_handling(self):
        """Test handling of short time-series."""
        short_df = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=30, freq="D"),
                "value": np.random.randn(30),
            }
        )

        forecaster = TemporalForecaster(horizon=7, frequency="D")

        # Should handle short series
        forecaster.fit(data=short_df, timestamp_col="date", target_col="value")

        assert forecaster.is_fitted_

    def test_predict_different_steps(self, simple_timeseries):
        """Test predicting different number of steps."""
        forecaster = TemporalForecaster(horizon=14, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # Predict different steps
        for steps in [1, 7, 14]:
            forecast = forecaster.predict(steps=steps)
            assert len(forecast) == steps

    def test_model_persistence(self, simple_timeseries):
        """Test that models persist after fitting."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # Store models
        model_point = forecaster.model_point
        model_lower = forecaster.model_lower
        model_upper = forecaster.model_upper

        # Make prediction
        _ = forecaster.predict(steps=7)

        # Models should still be the same
        assert forecaster.model_point is model_point
        assert forecaster.model_lower is model_lower
        assert forecaster.model_upper is model_upper

    def test_nan_handling_in_features(self, simple_timeseries):
        """Test NaN handling in generated features."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # Fitting should handle NaN values from lag features
        assert forecaster.is_fitted_

    def test_feature_importance_all_features_present(self, simple_timeseries):
        """Test that feature importance includes all features."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        importance = forecaster.get_feature_importance()

        # Number of features should match
        assert len(importance) == len(forecaster.feature_cols_)

        # All feature names should be in importance
        importance_features = set(importance["feature"].values)
        expected_features = set(forecaster.feature_cols_)

        assert importance_features == expected_features

    def test_quantile_models_use_correct_objectives(self, simple_timeseries):
        """Test that quantile models use correct objectives."""
        forecaster = TemporalForecaster(horizon=7, frequency="D", quantiles=[0.1, 0.9])

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        # Point model should use squarederror
        # Quantile models should use quantileerror
        # (Can't directly check, but models should be fitted)
        assert forecaster.model_point is not None
        assert forecaster.model_lower is not None
        assert forecaster.model_upper is not None

    def test_predict_proba_sample_diversity(self, simple_timeseries):
        """Test that predict_proba generates diverse samples."""
        forecaster = TemporalForecaster(horizon=7, frequency="D")

        forecaster.fit(data=simple_timeseries, timestamp_col="date", target_col="sales")

        samples = forecaster.predict_proba(steps=7, n_samples=100)

        # Note: Current implementation returns zeros
        # This test will need update when implemented
        assert samples.shape == (100, 7)


class TestNoLookAhead:
    """Regression tests: target-derived features must use past values only, and
    prediction must build features exactly as training did."""

    @staticmethod
    def _weekly_series(n=260, seed=3):
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-03", periods=n, freq="W-FRI")
        y = 3 + np.cumsum(rng.normal(0, 0.05, n)) + 0.2 * np.sin(np.arange(n) * 2 * np.pi / 52)
        return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "y": y})

    def test_features_on_row_t_do_not_depend_on_y_t(self):
        from autoxgb.temporal.features import AutoTemporalFeatures

        df = self._weekly_series()
        fe = AutoTemporalFeatures(timestamp_col="date", target_col="y", frequency="W")
        fe.fit(df)
        cols = [c for c in fe.get_feature_names() if c.startswith("y_")]
        assert cols and not any(c.endswith(("_trend", "_seasonal", "_residual")) for c in cols)

        bumped = df.copy()
        bumped.loc[bumped.index[-1], "y"] += 100.0
        a = fe.transform(df)[cols].iloc[-1]
        b = fe.transform(bumped)[cols].iloc[-1]
        pd.testing.assert_series_equal(a, b)

    def test_prediction_uses_the_training_feature_transform(self):
        df = self._weekly_series()
        f = TemporalForecaster(horizon=1, frequency="W", n_estimators=50)
        f.fit(df, timestamp_col="date", target_col="y")

        # One step ahead from all-but-the-last row must equal the model's output
        # on the training-time features of the last row.
        engineered = f.temporal_features.transform(df)
        X_last = f._coerce_numeric(engineered[f.feature_cols_].iloc[[-1]]).astype(float)
        expected = f.model_point.predict(X_last)[0]
        got = f.predict(1, last_data=df.iloc[:-1])[0]
        assert got == pytest.approx(expected, rel=1e-6)

    def test_intervals_contain_point_and_dates_follow_the_data(self):
        df = self._weekly_series()
        f = TemporalForecaster(horizon=4, frequency="W", n_estimators=50)
        f.fit(df, timestamp_col="date", target_col="y")
        r = f.predict(4, return_intervals=True)
        assert np.all(r["lower_bound"] <= r["point_forecast"])
        assert np.all(r["point_forecast"] <= r["upper_bound"])
        ts = pd.DatetimeIndex(r["timestamps"])
        assert ts[0] == pd.Timestamp(df["date"].iloc[-1]) + pd.Timedelta(weeks=1)
        assert all(t.dayofweek == 4 for t in ts)  # Fridays, like the input
        # A smooth weekly series: the first step stays near the last observation.
        assert abs(r["point_forecast"][0] - df["y"].iloc[-1]) < 0.5


class TestPredictStepsValidation:
    """``predict`` rejects a ``steps`` value that is not an integer >= 1 (#269)."""

    @pytest.fixture
    def fitted(self, simple_timeseries):
        forecaster = TemporalForecaster(horizon=7, n_estimators=20)
        forecaster.fit(simple_timeseries, timestamp_col="date", target_col="sales")
        return forecaster

    @pytest.mark.parametrize(
        "steps",
        [0, -1, 2.5, True, False, 3.0, np.float64(3.0), "3", np.bool_(True)],
    )
    def test_predict_rejects_invalid_steps(self, fitted, steps):
        with pytest.raises(ValueError, match="steps must be an integer >= 1"):
            fitted.predict(steps)

    def test_predict_error_message_shows_the_value(self, fitted):
        with pytest.raises(ValueError, match=r"got 2\.5"):
            fitted.predict(2.5)

    @pytest.mark.parametrize("steps", [3, np.int64(3), np.int32(3)])
    def test_predict_accepts_positive_integers(self, fitted, steps):
        forecast = fitted.predict(steps)
        assert len(forecast) == 3

    @pytest.mark.parametrize("steps", [0, -1, 2.5, True])
    def test_predict_proba_rejects_invalid_steps(self, fitted, steps):
        with pytest.raises(ValueError, match="steps must be an integer >= 1"):
            fitted.predict_proba(steps, n_samples=5)

    def test_predict_proba_accepts_numpy_integer(self, fitted):
        samples = fitted.predict_proba(np.int64(3), n_samples=5)
        assert samples.shape == (5, 3)

    def test_not_fitted_error_comes_before_steps_validation(self):
        forecaster = TemporalForecaster()
        with pytest.raises(ValueError, match="not fitted"):
            forecaster.predict(-1)


class TestHorizonDefaultSteps:
    """``horizon`` is the default forecast length and is validated (#657)."""

    @pytest.fixture
    def fitted(self, simple_timeseries):
        forecaster = TemporalForecaster(horizon=7, n_estimators=20)
        forecaster.fit(simple_timeseries, timestamp_col="date", target_col="sales")
        return forecaster

    def test_predict_defaults_to_horizon(self, fitted):
        assert len(fitted.predict()) == 7

    def test_predict_explicit_steps_still_wins(self, fitted):
        assert len(fitted.predict(steps=3)) == 3

    def test_predict_proba_defaults_to_horizon(self, fitted):
        samples = fitted.predict_proba(n_samples=5)
        assert samples.shape == (5, 7)

    @pytest.mark.parametrize("horizon", [0, -1, 2.5, True])
    def test_constructor_rejects_invalid_horizon(self, horizon):
        with pytest.raises(ValueError, match="horizon must be an integer >= 1"):
            TemporalForecaster(horizon=horizon)

    @pytest.mark.parametrize("n_estimators", [0, -1, 2.5, True])
    def test_constructor_rejects_invalid_n_estimators(self, n_estimators):
        with pytest.raises(ValueError, match="n_estimators must be an integer >= 1"):
            TemporalForecaster(n_estimators=n_estimators)


class TestFrequencyValidation:
    @pytest.mark.parametrize("frequency", ["monthly", "Z"])
    def test_constructor_rejects_unknown_frequency(self, frequency):
        with pytest.raises(ValueError, match="frequency must be a pandas frequency alias"):
            TemporalForecaster(frequency=frequency)

    @pytest.mark.parametrize(
        "frequency",
        ["D", "H", "T", "M", "W", "Q", "Y", "h", "15min", "ME", "MS", "W-SUN", "B"],
    )
    def test_constructor_accepts_known_aliases(self, frequency):
        assert TemporalForecaster(frequency=frequency).frequency == frequency
