"""Tests for AutoLagSelector."""

import inspect
import re

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.lags import AutoLagSelector


@pytest.mark.parametrize("method", ["acf", "pacf"])
@pytest.mark.parametrize("count", [5, 12])
def test_strongest_significant_lags(method, count):
    selector = AutoLagSelector()
    values = np.array([1.0, 0.2, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.35, 0.45, -0.9, 0.95])
    values = values[: count + 1]
    confint = np.column_stack((values - 0.01, values + 0.01))
    setattr(selector, f"{method}_values_", (values, confint))

    selected = getattr(selector, f"_select_from_{method}")()
    assert selected == (list(range(1, 6)) if count == 5 else list(range(3, 13)))


@pytest.fixture
def simple_series():
    """Create a simple time-series for testing."""
    np.random.seed(42)
    return pd.Series(np.random.randn(100))


@pytest.fixture
def seasonal_series():
    """Create a seasonal time-series."""
    np.random.seed(42)
    t = np.arange(200)
    # Weekly seasonality + trend + noise
    seasonal = 10 * np.sin(2 * np.pi * t / 7)
    trend = 0.1 * t
    noise = np.random.randn(200) * 2
    return pd.Series(seasonal + trend + noise)


@pytest.fixture
def ar_series():
    """Create an AR(2) process."""
    np.random.seed(42)
    n = 150
    y = np.zeros(n)
    y[0] = np.random.randn()
    y[1] = np.random.randn()
    for i in range(2, n):
        y[i] = 0.6 * y[i - 1] + 0.3 * y[i - 2] + np.random.randn() * 0.5
    return pd.Series(y)


class TestAutoLagSelector:
    """Test AutoLagSelector functionality."""

    def test_initialization_default(self):
        """Test default initialization."""
        selector = AutoLagSelector()
        assert selector.max_lags == 30
        assert selector.method == "auto"
        assert selector.seasonal_period is None
        assert selector.significance_level == 0.05
        assert not selector.is_fitted_

    def test_initialization_custom(self):
        """Test custom initialization."""
        selector = AutoLagSelector(
            max_lags=20, method="acf", seasonal_period=7, significance_level=0.01
        )
        assert selector.max_lags == 20
        assert selector.method == "acf"
        assert selector.seasonal_period == 7
        assert selector.significance_level == 0.01

    def test_invalid_method(self):
        """Test invalid method raises error."""
        with pytest.raises(ValueError, match="method must be one of"):
            AutoLagSelector(method="invalid")

    def test_fit_simple_series(self, simple_series):
        """Test fitting on simple series."""
        selector = AutoLagSelector(max_lags=10)
        selector.fit(simple_series)

        assert selector.is_fitted_
        assert isinstance(selector.selected_lags_, list)
        assert len(selector.selected_lags_) > 0
        assert all(isinstance(lag, int) for lag in selector.selected_lags_)
        assert all(lag > 0 for lag in selector.selected_lags_)
        assert all(lag <= selector.max_lags for lag in selector.selected_lags_)

    def test_fit_seasonal_series(self, seasonal_series):
        """Test fitting on seasonal series."""
        selector = AutoLagSelector(max_lags=20, seasonal_period=7)
        selector.fit(seasonal_series)

        assert selector.is_fitted_
        # Should detect lag 7 or nearby
        assert any(6 <= lag <= 8 for lag in selector.selected_lags_)

    def test_fit_ar_series(self, ar_series):
        """Test fitting on AR(2) series."""
        selector = AutoLagSelector(max_lags=10, method="pacf")
        selector.fit(ar_series)

        assert selector.is_fitted_
        # Should detect lags 1 and 2
        assert 1 in selector.selected_lags_
        assert 2 in selector.selected_lags_

    def test_method_acf(self, seasonal_series):
        """Test ACF-based lag selection."""
        selector = AutoLagSelector(max_lags=15, method="acf")
        selector.fit(seasonal_series)

        assert selector.is_fitted_
        assert len(selector.selected_lags_) > 0

    def test_method_pacf(self, ar_series):
        """Test PACF-based lag selection."""
        selector = AutoLagSelector(max_lags=10, method="pacf")
        selector.fit(ar_series)

        assert selector.is_fitted_
        assert len(selector.selected_lags_) > 0

    def test_method_both(self, seasonal_series):
        """Test combined ACF+PACF lag selection."""
        selector = AutoLagSelector(max_lags=15, method="both")
        selector.fit(seasonal_series)

        assert selector.is_fitted_
        assert len(selector.selected_lags_) > 0

    def test_transform_with_dataframe(self, simple_series):
        """Test transform on DataFrame."""
        selector = AutoLagSelector(max_lags=5)
        selector.fit(simple_series)

        df = pd.DataFrame({"value": simple_series})
        df_transformed = selector.transform(df, target_col="value")

        # Check lag columns added
        for lag in selector.selected_lags_:
            assert f"value_lag_{lag}" in df_transformed.columns

        # Check lag values are correct
        if 1 in selector.selected_lags_:
            expected = simple_series.shift(1)
            actual = df_transformed["value_lag_1"]
            pd.testing.assert_series_equal(
                expected.reset_index(drop=True), actual.reset_index(drop=True), check_names=False
            )

    def test_transform_without_fit_raises_error(self):
        """Test transform without fit raises error."""
        selector = AutoLagSelector()
        df = pd.DataFrame({"value": [1, 2, 3]})

        with pytest.raises(ValueError, match="not fitted"):
            selector.transform(df, target_col="value")

    def test_fit_transform(self, simple_series):
        """Test fit_transform convenience method."""
        selector = AutoLagSelector(max_lags=5)
        df = pd.DataFrame({"value": simple_series})

        df_transformed = selector.fit_transform(df, target_col="value")

        assert selector.is_fitted_
        assert len(selector.selected_lags_) > 0
        for lag in selector.selected_lags_:
            assert f"value_lag_{lag}" in df_transformed.columns

    def test_get_acf_values(self, simple_series):
        """Test getting ACF values."""
        selector = AutoLagSelector(max_lags=10)
        selector.fit(simple_series)

        acf_values = selector.get_acf_values()

        assert isinstance(acf_values, np.ndarray)
        assert len(acf_values) == selector.max_lags + 1
        assert acf_values[0] == pytest.approx(1.0)  # ACF at lag 0 is 1

    def test_get_pacf_values(self, simple_series):
        """Test getting PACF values."""
        selector = AutoLagSelector(max_lags=10)
        selector.fit(simple_series)

        pacf_values = selector.get_pacf_values()

        assert isinstance(pacf_values, np.ndarray)
        assert len(pacf_values) == selector.max_lags + 1

    def test_get_acf_pacf_without_fit_raises_error(self):
        """Test getting ACF/PACF without fit raises error."""
        selector = AutoLagSelector()

        with pytest.raises(ValueError, match="not fitted"):
            selector.get_acf_values()

        with pytest.raises(ValueError, match="not fitted"):
            selector.get_pacf_values()

    def test_min_lags_constraint(self, simple_series):
        """Test minimum lags constraint."""
        selector = AutoLagSelector(max_lags=3, min_lags=2)
        selector.fit(simple_series)

        # Should have at least min_lags selected
        assert len(selector.selected_lags_) >= 2

    def test_min_lags_preserves_selected_lags(self):
        data = np.random.default_rng(42).normal(size=100)
        original = AutoLagSelector(seasonal_period=10).fit(data).selected_lags_
        minimum = len(original) + 2
        selector = AutoLagSelector(seasonal_period=10, min_lags=minimum).fit(data)

        assert {10, 20, 30}.issubset(original)
        assert len(selector.selected_lags_) == minimum
        assert set(original).issubset(selector.selected_lags_)
        missing = [lag for lag in range(1, minimum + 1) if lag not in original]
        assert selector.selected_lags_ == sorted(original + missing[:2])

    @pytest.mark.parametrize(
        "options, expected",
        [
            ({}, [1, 2]),
            ({"seasonal_period": 5}, [1, 2, 5]),
            ({"seasonal_period": 5, "max_lags": 1}, [1]),
            ({"seasonal_period": 5, "max_lags": 4}, [1, 2]),
            ({"seasonal_period": 5, "min_lags": 4}, [1, 2, 3, 5]),
            ({"seasonal_period": 5, "max_lags": 3, "min_lags": 4}, [1, 2, 3]),
        ],
    )
    def test_short_series_lag_selection(self, options, expected):
        selector = AutoLagSelector(**options).fit(np.arange(10.0))
        assert selector.selected_lags_ == expected

    def test_numpy_array_input(self):
        """Test fitting with numpy array."""
        np.random.seed(42)
        data = np.random.randn(100)

        selector = AutoLagSelector(max_lags=5)
        selector.fit(data)

        assert selector.is_fitted_
        assert len(selector.selected_lags_) > 0

    def test_seasonal_lags_included(self, seasonal_series):
        """Test seasonal lags are included when seasonal_period specified."""
        selector = AutoLagSelector(max_lags=20, seasonal_period=7, include_seasonal_lags=True)
        selector.fit(seasonal_series)

        # Should include lag 7 (seasonal period)
        assert 7 in selector.selected_lags_

    def test_seasonal_lags_are_shorter_than_fitted_series(self):
        """Seasonal lags must leave at least one historical observation."""
        series = pd.Series(np.random.default_rng(0).normal(size=20), name="value")
        selector = AutoLagSelector(max_lags=30, seasonal_period=7).fit(series)

        assert all(lag < len(series) for lag in selector.selected_lags_)

        transformed = selector.transform(series.to_frame(), target_col="value")
        lag_columns = [f"value_lag_{lag}" for lag in selector.selected_lags_]
        assert not transformed[lag_columns].isna().all().any()

    def test_short_series_handling(self):
        """Test handling of short time-series."""
        short_series = pd.Series(np.random.randn(10))

        selector = AutoLagSelector(max_lags=20)
        selector.fit(short_series)

        # Should adjust max_lags for short series
        assert all(lag < len(short_series) for lag in selector.selected_lags_)

    def test_constant_series(self):
        """Test handling of constant series."""
        constant_series = pd.Series(np.ones(100))

        selector = AutoLagSelector(max_lags=10)
        selector.fit(constant_series)

        # Should handle gracefully (may return empty or default lags)
        assert selector.is_fitted_
        assert isinstance(selector.selected_lags_, list)

    def test_lags_are_sorted(self, simple_series):
        """Test that selected lags are sorted."""
        selector = AutoLagSelector(max_lags=15)
        selector.fit(simple_series)

        assert selector.selected_lags_ == sorted(selector.selected_lags_)

    def test_no_duplicate_lags(self, simple_series):
        """Test that selected lags have no duplicates."""
        selector = AutoLagSelector(max_lags=15, method="both")
        selector.fit(simple_series)

        assert len(selector.selected_lags_) == len(set(selector.selected_lags_))

    def test_missing_values_keep_the_seasonal_correlation(self):
        """Interpolating gaps keeps the lag-7 ACF instead of shifting it away."""
        rng = np.random.default_rng(0)
        t = np.arange(400)
        values = np.sin(2 * np.pi * t / 7) + 0.1 * rng.normal(size=400)
        complete = AutoLagSelector(max_lags=10, method="acf").fit(pd.Series(values))
        gapped_values = values.copy()
        gapped_values[::5] = np.nan
        gapped = AutoLagSelector(max_lags=10, method="acf").fit(pd.Series(gapped_values))

        def lag_seven(selector):
            acf_values = selector.acf_values_
            return acf_values[0][7] if isinstance(acf_values, tuple) else acf_values[7]

        assert lag_seven(complete) > 0.8
        assert lag_seven(gapped) > 0.8

    def test_all_missing_series_falls_back(self):
        """An all-NaN series still selects the default lag without raising."""
        selector = AutoLagSelector(max_lags=10).fit(pd.Series([np.nan] * 50))

        assert selector.is_fitted_
        assert selector.selected_lags_ == [1]

    @pytest.mark.parametrize(
        "refit_data, expected_lags",
        [
            (np.full(20, np.nan), [1]),
            (np.arange(10.0), [1, 2]),
        ],
    )
    def test_refit_on_short_series_clears_stale_correlations(
        self, seasonal_series, refit_data, expected_lags
    ):
        """Refitting on short or all-NaN data must clear previous ACF/PACF arrays."""
        selector = AutoLagSelector(max_lags=10).fit(seasonal_series)
        assert selector.get_acf_values() is not None
        assert selector.get_pacf_values() is not None

        selector.fit(refit_data)

        assert selector.is_fitted_
        assert selector.selected_lags_ == expected_lags
        assert selector.get_acf_values() is None
        assert selector.get_pacf_values() is None
        assert selector.acf_values_ is None
        assert selector.pacf_values_ is None

    @pytest.mark.parametrize(
        "max_lags, seasonal_period, expected_lags",
        [
            (2, None, [1, 2]),
            (1, None, [1]),
            (5, 12, [1]),
        ],
    )
    def test_no_significant_lag_fallback_respects_max_lags(
        self, max_lags, seasonal_period, expected_lags
    ):
        """Fallback lags must not exceed max_lags when no lag is significant."""
        noise = np.random.default_rng(0).normal(size=300)
        selector = AutoLagSelector(max_lags=max_lags, seasonal_period=seasonal_period).fit(noise)

        assert selector.selected_lags_ == expected_lags
        assert max(selector.selected_lags_) <= max_lags

    def test_fallback_keeps_seasonal_lag_within_max_lags(self, monkeypatch):
        """Fallback keeps seasonal_period when both selectors find no significant lags."""
        monkeypatch.setattr(AutoLagSelector, "_select_from_acf", lambda self: [])
        monkeypatch.setattr(AutoLagSelector, "_select_from_pacf", lambda self: [])
        noise = np.random.default_rng(0).normal(size=300)
        selector = AutoLagSelector(
            max_lags=30, seasonal_period=12, include_seasonal_lags=False
        ).fit(noise)
        assert selector.selected_lags_ == [1, 12]

    def test_docstring_documents_every_constructor_parameter(self):
        """The class docstring's Args section lists exactly the constructor's parameters."""
        # cleandoc gives the same indentation on every Python version (3.13 strips it itself).
        docstring = inspect.cleandoc(AutoLagSelector.__doc__ or "")
        parameters = list(inspect.signature(AutoLagSelector).parameters)
        args = docstring.split("Args:", 1)[1].split("\n\n", 1)[0]
        documented = re.findall(r"^ {4}(\w+):", args, flags=re.MULTILINE)

        missing = [name for name in parameters if name not in documented]
        unknown = [name for name in documented if name not in parameters]
        assert not missing, f"parameters missing from the docstring: {missing}"
        assert not unknown, f"docstring documents unknown parameters: {unknown}"


class TestAutoLagSelectorArgumentValidation:
    """Constructor arguments are validated before they can select bad lags."""

    @pytest.mark.parametrize("max_lags", [-3, 0, True, 2.5, "30", None])
    def test_invalid_max_lags_rejected(self, max_lags):
        with pytest.raises(ValueError, match="max_lags must be an integer >= 1"):
            AutoLagSelector(max_lags=max_lags)

    @pytest.mark.parametrize("min_lags", [-1, 0, True, 2.5, "1", None])
    def test_invalid_min_lags_rejected(self, min_lags):
        with pytest.raises(ValueError, match="min_lags must be an integer >= 1"):
            AutoLagSelector(min_lags=min_lags)

    @pytest.mark.parametrize("seasonal_period", [-4, 0, True, 2.5, "7"])
    def test_invalid_seasonal_period_rejected(self, seasonal_period):
        with pytest.raises(ValueError, match="seasonal_period must be None or an integer >= 1"):
            AutoLagSelector(seasonal_period=seasonal_period)

    @pytest.mark.parametrize(
        "significance_level", [-0.1, 0, 1, 1.5, True, "0.05", None, float("nan")]
    )
    def test_invalid_significance_level_rejected(self, significance_level):
        with pytest.raises(
            ValueError, match="significance_level must be a number with 0 < value < 1"
        ):
            AutoLagSelector(significance_level=significance_level)

    def test_numpy_integer_arguments_accepted(self):
        selector = AutoLagSelector(
            max_lags=np.int64(30), min_lags=np.int32(2), seasonal_period=np.int64(7)
        )
        assert selector.max_lags == 30
        assert selector.min_lags == 2
        assert selector.seasonal_period == 7
        assert type(selector.seasonal_period) is int

    def test_negative_seasonal_period_cannot_produce_negative_lags(self):
        noise = np.random.default_rng(0).normal(size=300)
        with pytest.raises(ValueError, match="seasonal_period"):
            AutoLagSelector(seasonal_period=-4).fit(noise)
