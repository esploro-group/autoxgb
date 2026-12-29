"""Tests for SeasonalityDetector."""

import warnings

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.seasonality import SeasonalityDetector


@pytest.fixture
def non_seasonal_series():
    """Create a non-seasonal time-series."""
    np.random.seed(42)
    return pd.Series(np.random.randn(200))


@pytest.fixture
def weekly_seasonal_series():
    """Create a weekly seasonal time-series."""
    np.random.seed(42)
    t = np.arange(200)
    seasonal = 10 * np.sin(2 * np.pi * t / 7)  # Weekly pattern
    trend = 0.05 * t
    noise = np.random.randn(200) * 1
    return pd.Series(seasonal + trend + noise)


@pytest.fixture
def daily_seasonal_series():
    """Create a daily seasonal time-series (24-hour)."""
    np.random.seed(42)
    t = np.arange(500)
    seasonal = 8 * np.sin(2 * np.pi * t / 24)  # Daily pattern
    noise = np.random.randn(500) * 0.5
    return pd.Series(seasonal + noise)


@pytest.fixture
def multi_seasonal_series():
    """Create time-series with multiple seasonal components."""
    np.random.seed(42)
    t = np.arange(365)
    weekly = 5 * np.sin(2 * np.pi * t / 7)
    monthly = 3 * np.sin(2 * np.pi * t / 30)
    noise = np.random.randn(365) * 1
    return pd.Series(weekly + monthly + noise)


class TestSeasonalityDetector:
    """Test SeasonalityDetector functionality."""

    def test_initialization_default(self):
        """Test default initialization."""
        detector = SeasonalityDetector()
        assert detector.min_period == 2
        assert detector.max_period is None
        assert detector.significance_level == 0.05

    def test_initialization_custom(self):
        """Test custom initialization."""
        detector = SeasonalityDetector(min_period=4, max_period=50, significance_level=0.01)
        assert detector.min_period == 4
        assert detector.max_period == 50
        assert detector.significance_level == 0.01

    @pytest.mark.parametrize("min_period", [0, -1, True, False, np.bool_(True), 2.5, "7", None])
    def test_invalid_min_period_raises_error(self, min_period):
        with pytest.raises(ValueError, match="min_period must be an integer >= 1"):
            SeasonalityDetector(min_period=min_period)

    @pytest.mark.parametrize("max_period", [0, -1, True, False, np.bool_(True), 2.5, "7", 1])
    def test_invalid_max_period_raises_error(self, max_period):
        with pytest.raises(ValueError, match="max_period must be an integer >= min_period"):
            SeasonalityDetector(max_period=max_period)

    def test_reversed_period_bounds_raise_error(self):
        with pytest.raises(ValueError, match="max_period must be an integer >= min_period"):
            SeasonalityDetector(min_period=30, max_period=5)

    @pytest.mark.parametrize("significance_level", [0, 1, -0.1, 5, float("nan"), True])
    def test_invalid_significance_level_raises_error(self, significance_level):
        with pytest.raises(
            ValueError, match="significance_level must be a finite number between 0 and 1"
        ):
            SeasonalityDetector(significance_level=significance_level)

    @pytest.mark.parametrize("significance_level", [0.01, 0.05])
    def test_valid_significance_level_is_accepted(self, significance_level):
        detector = SeasonalityDetector(significance_level=significance_level)
        assert detector.significance_level == significance_level

    def test_equal_period_bounds_and_numpy_integers(self):
        detector = SeasonalityDetector(min_period=np.int64(1), max_period=np.int64(1))
        assert detector.min_period == detector.max_period == 1
        assert type(detector.min_period) is int
        assert type(detector.max_period) is int

    @pytest.mark.parametrize("data", [np.ones(50), np.arange(3)])
    def test_invalid_method_rejected_before_early_returns(self, data):
        with pytest.raises(ValueError, match="method must be one of"):
            SeasonalityDetector().detect(data, method="fftt")

    @pytest.mark.parametrize("data", [np.ones(50), np.arange(3)])
    def test_no_seasonality_result_includes_periods_key(self, data):
        result = SeasonalityDetector().detect(data)
        assert result["has_seasonality"] is False
        assert "periods" in result
        assert result["periods"] == []
        assert result["detected_periods"] == []

    def test_detect_period_seven_with_defaults(self):
        data = np.sin(np.arange(200) * 2 * np.pi / 7)
        result = SeasonalityDetector().detect(data)
        assert result["has_seasonality"] is True
        assert result["dominant_period"] == 7

    def test_detect_non_seasonal_series(self, non_seasonal_series):
        """Test detection on non-seasonal series."""
        detector = SeasonalityDetector()
        result = detector.detect(non_seasonal_series)

        assert isinstance(result, dict)
        assert "has_seasonality" in result
        assert "dominant_period" in result
        assert "strength" in result
        assert "seasonality_type" in result

        # Should not detect seasonality
        assert result["has_seasonality"] is False

    def test_detect_weekly_seasonal_series(self, weekly_seasonal_series):
        """Test detection on weekly seasonal series."""
        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series)

        # Should detect seasonality
        assert result["has_seasonality"] is True
        # Should detect period close to 7
        assert 6 <= result["dominant_period"] <= 8
        # Should have significant strength
        assert result["strength"] > 0.5

    def test_detect_daily_seasonal_series(self, daily_seasonal_series):
        """Test detection on daily seasonal series."""
        detector = SeasonalityDetector()
        result = detector.detect(daily_seasonal_series)

        # Should detect seasonality
        assert result["has_seasonality"] is True
        # Should detect period close to 24
        assert 22 <= result["dominant_period"] <= 26

    def test_detect_with_fft_method(self, weekly_seasonal_series):
        """Test FFT-based detection."""
        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series, method="fft")

        assert result["has_seasonality"] is True
        assert 6 <= result["dominant_period"] <= 8

    def test_detect_with_acf_method(self, weekly_seasonal_series):
        """Test ACF-based detection."""
        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series, method="acf")

        assert result["has_seasonality"] is True
        assert result["dominant_period"] > 0

    def test_detect_with_auto_method(self, weekly_seasonal_series):
        """Test auto method (uses both FFT and ACF)."""
        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series, method="auto")

        assert result["has_seasonality"] is True
        assert result["dominant_period"] > 0

    def test_invalid_method_raises_error(self, weekly_seasonal_series):
        """Test invalid method raises error."""
        detector = SeasonalityDetector()

        with pytest.raises(ValueError, match="method must be one of"):
            detector.detect(weekly_seasonal_series, method="invalid")

    def test_detect_multiple_periods(self, multi_seasonal_series):
        """Test detection of multiple seasonal periods."""
        detector = SeasonalityDetector()
        result = detector.detect(multi_seasonal_series)

        assert "periods" in result
        assert isinstance(result["periods"], list)
        # Should detect at least one period
        assert len(result["periods"]) > 0

    def test_seasonality_type_determination(self, weekly_seasonal_series):
        """Test seasonality type (additive vs multiplicative)."""
        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series)

        assert "seasonality_type" in result
        assert result["seasonality_type"] in ["additive", "multiplicative", "none"]

    def test_detect_multiplicative_cycles(self):
        levels = np.arange(1, 21, dtype=float)
        pattern = np.array([1.0, 2.0, 3.0, 2.0])
        data = (levels[:, None] * pattern).ravel()

        result = SeasonalityDetector().detect(data)

        assert result["dominant_period"] == 4
        assert result["seasonality_type"] == "multiplicative"

    @pytest.mark.parametrize(
        "cycles",
        [
            (np.arange(1, 9)[:, None] * [-1.0, 0.0, 1.0, 0.0]) + 10,
            np.arange(8)[:, None] + [1.0, 2.0, 3.0, 2.0],
            np.array([[1.0, 2.0, 3.0, 2.0]]),
        ],
        ids=["constant-level", "constant-spread", "one-full-cycle"],
    )
    def test_undefined_correlation_is_additive_without_warnings(self, cycles):
        data = np.append(cycles.ravel(), 1.0)  # Ignore the incomplete final cycle.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            result = SeasonalityDetector()._determine_seasonality_type(data, 4)

        assert result == "additive"
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    def test_additive_seasonality(self):
        """Test detection of additive seasonality."""
        np.random.seed(42)
        t = np.arange(200)
        # Additive: Y = T + S + N
        trend = 100 + 0.1 * t
        seasonal = 10 * np.sin(2 * np.pi * t / 7)
        noise = np.random.randn(200) * 1
        series = pd.Series(trend + seasonal + noise)

        detector = SeasonalityDetector()
        result = detector.detect(series)

        assert result["has_seasonality"] is True
        # Should detect as additive (though this can be challenging)
        assert result["seasonality_type"] in ["additive", "multiplicative"]

    def test_multiplicative_seasonality(self):
        """Test detection of multiplicative seasonality."""
        np.random.seed(42)
        t = np.arange(200)
        # Multiplicative: Y = T * S * N
        trend = 100 + 0.5 * t
        seasonal = 1 + 0.2 * np.sin(2 * np.pi * t / 7)
        noise = 1 + np.random.randn(200) * 0.05
        series = pd.Series(trend * seasonal * noise)

        detector = SeasonalityDetector()
        result = detector.detect(series)

        assert result["has_seasonality"] is True

    def test_with_timestamp(self, weekly_seasonal_series):
        """Test detection with timestamp information."""
        dates = pd.date_range("2024-01-01", periods=len(weekly_seasonal_series), freq="D")

        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series, timestamp=dates)

        assert result["has_seasonality"] is True

    def test_frequency_does_not_change_detection(self, weekly_seasonal_series):
        dates = pd.date_range("2024-01-01", periods=len(weekly_seasonal_series), freq="D")
        detector = SeasonalityDetector()
        with_dates = detector.detect(weekly_seasonal_series, timestamp=dates)
        without_dates = detector.detect(weekly_seasonal_series)

        assert "frequency" in with_dates
        assert with_dates.pop("frequency") == "D"
        assert "frequency" in without_dates
        assert without_dates.pop("frequency") is None
        assert with_dates == without_dates

    def test_frequency_on_constant_series(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        result = SeasonalityDetector().detect(np.ones(10), timestamp=dates)
        assert result["has_seasonality"] is False
        assert result.get("frequency") == "D"

    @pytest.mark.parametrize("days", [[1, 2], [1, 2, 4, 7]])
    def test_frequency_unknown(self, days):
        dates = pd.to_datetime([f"2024-01-{day:02d}" for day in days])
        result = SeasonalityDetector().detect(np.ones(len(days)), timestamp=dates)
        assert "frequency" in result
        assert result["frequency"] is None

    def test_timestamp_length_checked_before_dropping_missing_values(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        with pytest.raises(ValueError, match="3.*4"):
            SeasonalityDetector().detect([np.nan, 1, 2, 3], timestamp=dates)

    def test_min_max_period_constraints(self):
        """Test min and max period constraints."""
        np.random.seed(42)
        t = np.arange(200)
        seasonal = 10 * np.sin(2 * np.pi * t / 7)
        series = pd.Series(seasonal + np.random.randn(200))

        # Set max_period below the true period
        detector = SeasonalityDetector(min_period=2, max_period=5)
        result = detector.detect(series)

        # Might not detect due to constraint
        if result["has_seasonality"]:
            assert 2 <= result["dominant_period"] <= 5

    def test_numpy_array_input(self):
        """Test with numpy array input."""
        np.random.seed(42)
        t = np.arange(200)
        seasonal = 10 * np.sin(2 * np.pi * t / 7)
        data = seasonal + np.random.randn(200)

        detector = SeasonalityDetector()
        result = detector.detect(data)

        assert result["has_seasonality"] is True
        assert isinstance(result["dominant_period"], int)

    @pytest.mark.parametrize("method", ["auto", "fft", "acf"])
    def test_python_list_input_matches_numpy_array(self, method):
        """Test that a plain Python list gives the same result as the same NumPy array."""
        values = [float(np.sin(2 * np.pi * i / 7) * 10 + (i % 7)) for i in range(70)]

        detector = SeasonalityDetector()
        from_list = detector.detect(values, method=method)
        from_array = detector.detect(np.array(values), method=method)

        assert from_list["dominant_period"] == from_array["dominant_period"]
        assert from_list["has_seasonality"] == from_array["has_seasonality"]
        assert from_list["seasonality_type"] == from_array["seasonality_type"]

    def test_short_series_handling(self):
        """Test handling of short time-series."""
        short_series = pd.Series(np.random.randn(20))

        detector = SeasonalityDetector()
        result = detector.detect(short_series)

        # Should handle gracefully
        assert isinstance(result, dict)
        assert "has_seasonality" in result

    def test_constant_series(self):
        """Test handling of constant series."""
        constant_series = pd.Series(np.ones(100))

        detector = SeasonalityDetector()
        result = detector.detect(constant_series)

        # Should not detect seasonality
        assert result["has_seasonality"] is False

    def test_strength_calculation(self, weekly_seasonal_series):
        """Test strength calculation."""
        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series)

        # Strength should be between 0 and 1
        assert 0 <= result["strength"] <= 1

    def test_very_strong_seasonality(self):
        """Test detection of very strong seasonality."""
        np.random.seed(42)
        t = np.arange(200)
        seasonal = 10 * np.sin(2 * np.pi * t / 7)
        noise = np.random.randn(200) * 0.1  # Very low noise
        series = pd.Series(seasonal + noise)

        detector = SeasonalityDetector()
        result = detector.detect(series)

        assert result["has_seasonality"] is True
        # Should have very high strength
        assert result["strength"] > 0.8

    def test_weak_seasonality(self):
        """Test detection of weak seasonality."""
        np.random.seed(42)
        t = np.arange(200)
        seasonal = 1 * np.sin(2 * np.pi * t / 7)  # Weak signal
        noise = np.random.randn(200) * 5  # High noise
        series = pd.Series(seasonal + noise)

        detector = SeasonalityDetector()
        result = detector.detect(series)

        # Might not detect weak seasonality
        if result["has_seasonality"]:
            # If detected, strength should be low
            assert result["strength"] < 0.5

    def test_periods_list_contains_dominant(self, weekly_seasonal_series):
        """Test that periods list contains dominant period."""
        detector = SeasonalityDetector()
        result = detector.detect(weekly_seasonal_series)

        if result["has_seasonality"] and "periods" in result:
            # Dominant period should be in periods list
            assert result["dominant_period"] in result["periods"]

    def test_detect_annual_seasonality(self):
        """Test detection of annual seasonality."""
        np.random.seed(42)
        t = np.arange(730)  # 2 years of daily data
        seasonal = 15 * np.sin(2 * np.pi * t / 365)  # Annual pattern
        noise = np.random.randn(730) * 2
        series = pd.Series(seasonal + noise)

        detector = SeasonalityDetector(max_period=400)
        result = detector.detect(series)

        assert result["has_seasonality"] is True
        # Should detect period close to 365
        assert 350 <= result["dominant_period"] <= 380

    def test_missing_values_preserve_weekly_period(self):
        data = np.sin(2 * np.pi * np.arange(364) / 7)
        data[::5] = np.nan

        result = SeasonalityDetector().detect(pd.Series(data))

        assert result["dominant_period"] == 7

    def test_trim_missing_edges_and_interpolate_interior(self):
        detector = SeasonalityDetector()
        complete = np.tile([0.0, 1.0, 2.0, 1.0], 20)
        data = np.pad(complete, (2, 3), constant_values=np.nan)
        data[3::4] = np.nan

        assert detector.detect(data) == detector.detect(complete)

    def test_all_missing_values_have_no_seasonality(self):
        result = SeasonalityDetector().detect(np.full(20, np.nan))

        assert result["has_seasonality"] is False
        assert result["dominant_period"] is None

    def test_series_with_missing_values(self):
        """Test handling of series with NaN values."""
        np.random.seed(42)
        t = np.arange(200)
        seasonal = 10 * np.sin(2 * np.pi * t / 7)
        series = pd.Series(seasonal + np.random.randn(200))
        # Introduce some NaN values
        series.iloc[50:55] = np.nan

        detector = SeasonalityDetector()
        # Should handle NaN gracefully (may interpolate or skip)
        result = detector.detect(series)

        assert isinstance(result, dict)
        assert "has_seasonality" in result


@pytest.mark.parametrize(
    ("frequency", "expected"),
    [
        ("min", [60, 60 * 24, 60 * 24 * 7]),
        ("T", [60, 60 * 24, 60 * 24 * 7]),
        ("h", [24, 24 * 7, 24 * 30]),
        ("H", [24, 24 * 7, 24 * 30]),
        ("D", [7, 30, 365]),
        ("B", [5, 21, 252]),
        ("2B", [5, 21, 252]),
        ("W", [4, 13, 52]),
        ("W-SUN", [4, 13, 52]),
        ("ME", [3, 6, 12]),
        ("MS", [3, 6, 12]),
        ("M", [3, 6, 12]),
        ("QE-DEC", [4]),
        ("QS-OCT", [4]),
        ("Q", [4]),
    ],
)
def test_get_seasonal_periods_by_kind_of_frequency(frequency, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert SeasonalityDetector().get_seasonal_periods(frequency) == expected


def test_get_seasonal_periods_of_an_inferred_hourly_frequency():
    inferred = pd.infer_freq(pd.date_range("2024-01-01", periods=10, freq="h"))

    assert SeasonalityDetector().get_seasonal_periods(inferred) == [24, 168, 720]


@pytest.mark.parametrize("frequency", ["not-a-freq", "YE", "s"])
def test_get_seasonal_periods_rejects_an_unknown_frequency(frequency):
    with pytest.raises(ValueError, match=frequency):
        SeasonalityDetector().get_seasonal_periods(frequency)
