"""Automatic temporal feature engineering for time-series."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from autoxgb.temporal.decomposition import TimeSeriesDecomposer
from autoxgb.temporal.holidays import HolidayCalendar
from autoxgb.temporal.lags import AutoLagSelector
from autoxgb.temporal.seasonality import SeasonalityDetector


class AutoTemporalFeatures:
    """Automatically generate temporal features for time-series data.

    Combines multiple temporal feature engineering techniques:
    - Lag features (with automatic selection)
    - Rolling statistics (mean, std, min, max)
    - Seasonality detection (period used for lag selection)
    - Calendar features (day, month, quarter, etc.)
    - Cyclical encoding (sin/cos)
    - Holiday features
    - Exponential moving averages

    Args:
        timestamp_col: Name of timestamp column
        target_col: Name of target column
        frequency: Data frequency ('D', 'H', 'T', etc.)
        max_lags: Maximum number of lags to consider
        rolling_windows: List of rolling window sizes
        include_holidays: Whether to include holiday features
        country: Country code for holidays
        seasonal_period: Seasonal period (auto-detected if None)

    Example:
        >>> temporal_fe = AutoTemporalFeatures(
        ...     timestamp_col='date',
        ...     target_col='sales',
        ...     frequency='D'
        ... )
        >>> analysis = temporal_fe.analyze(data)
        >>> data_engineered = temporal_fe.fit_transform(data)
    """

    def __init__(
        self,
        timestamp_col: str,
        target_col: str,
        frequency: str = "D",
        max_lags: int = 30,
        rolling_windows: Optional[List[int]] = None,
        include_holidays: bool = True,
        country: str = "US",
        seasonal_period: Optional[int] = None,
    ):
        self.timestamp_col = timestamp_col
        self.target_col = target_col
        self.frequency = frequency
        self.max_lags = max_lags
        if rolling_windows is None:
            rolling_windows = [7, 14, 30]
        if any(
            isinstance(w, bool) or not isinstance(w, (int, np.integer)) or w < 1
            for w in rolling_windows
        ):
            raise ValueError(
                f"rolling_windows must be a list of integers >= 1, got {rolling_windows!r}"
            )
        self.rolling_windows = rolling_windows
        self.include_holidays = include_holidays
        self.country = country
        if seasonal_period is not None and (
            isinstance(seasonal_period, bool)
            or not isinstance(seasonal_period, (int, np.integer))
            or seasonal_period < 1
        ):
            raise ValueError(
                f"seasonal_period must be None or an integer >= 1, got {seasonal_period!r}"
            )
        self.seasonal_period = seasonal_period

        # Components
        self.lag_selector = AutoLagSelector(max_lags=max_lags)
        self.seasonality_detector = SeasonalityDetector()
        self.decomposer: Optional[TimeSeriesDecomposer] = None
        self.holiday_calendar: Optional[HolidayCalendar] = None

        # Fitted attributes
        self.is_fitted_ = False
        self.detected_period_: Optional[int] = None
        self.selected_lags_: List[int] = []
        self.feature_names_: List[str] = []

    @property
    def _frequency_alias(self) -> str:
        """Use the legacy internal aliases for modern pandas frequencies."""
        freq = self.frequency.split("-", 1)[0]
        if freq in ("ME", "MS"):
            return "M"
        return {"h": "H", "min": "T", "s": "S"}.get(freq, freq)

    @property
    def _intraday(self) -> bool:
        """Whether the frequency is in hours, minutes or seconds, e.g. "h" or "15min"."""
        unit = self.frequency.lstrip("0123456789")
        return unit in ("H", "h", "T", "min", "S", "s")

    def analyze(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze time-series characteristics.

        Args:
            data: DataFrame with time-series data

        Returns:
            Dictionary with analysis results:
                - seasonality: Seasonality detection results
                - stationarity: Stationarity test results
                - trend_strength: Strength of trend component
                - seasonal_strength: Strength of seasonal component
        """
        # Ensure timestamp is datetime
        df = data.copy()
        if not pd.api.types.is_datetime64_any_dtype(df[self.timestamp_col]):
            df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col])

        # Detect seasonality
        seasonality_results = self.seasonality_detector.detect(
            df[self.target_col],
            timestamp=df[self.timestamp_col],
        )

        # If seasonality detected, calculate strengths
        if seasonality_results["has_seasonality"]:
            period = seasonality_results["dominant_period"]
            decomposer = TimeSeriesDecomposer(method="STL", period=period)

            try:
                trend_strength = decomposer.get_trend_strength(df[self.target_col])
                seasonal_strength = decomposer.get_seasonal_strength(df[self.target_col])
            except Exception:
                trend_strength = 0.0
                seasonal_strength = seasonality_results["strength"]
        else:
            trend_strength = 0.0
            seasonal_strength = 0.0

        return {
            "seasonality": seasonality_results,
            "trend_strength": trend_strength,
            "seasonal_strength": seasonal_strength,
            "data_length": len(df),
            "frequency": self.frequency,
        }

    def fit(self, data: pd.DataFrame) -> "AutoTemporalFeatures":
        """Fit temporal feature generator to data.

        Args:
            data: DataFrame with time-series data

        Returns:
            self
        """
        # Ensure timestamp is datetime
        df = data.copy()
        if not pd.api.types.is_datetime64_any_dtype(df[self.timestamp_col]):
            df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col])

        # Sort by timestamp
        df = df.sort_values(self.timestamp_col).reset_index(drop=True)

        # Detect seasonality
        seasonality_results = self.seasonality_detector.detect(df[self.target_col])

        if seasonality_results["has_seasonality"]:
            self.detected_period_ = seasonality_results["dominant_period"]
        else:
            # Use default period based on frequency
            default_periods = {"D": 7, "H": 24, "T": 60, "W": 4, "M": 12}
            self.detected_period_ = default_periods.get(self._frequency_alias, 7)

        # Use specified period if provided
        period = self.seasonal_period if self.seasonal_period is not None else self.detected_period_

        # Fit lag selector
        self.lag_selector = AutoLagSelector(
            max_lags=self.max_lags,
            seasonal_period=period,
        )
        self.lag_selector.fit(df[self.target_col])
        self.selected_lags_ = self.lag_selector.selected_lags_

        # Initialize decomposer if seasonality detected
        if seasonality_results["has_seasonality"]:
            self.decomposer = TimeSeriesDecomposer(
                method="STL",
                period=period,
                model=seasonality_results["seasonality_type"],
            )

        # Initialize holiday calendar if requested
        if self.include_holidays:
            self.holiday_calendar = HolidayCalendar(country=self.country)

        self.is_fitted_ = True

        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate temporal features for data.

        Args:
            data: DataFrame with time-series data

        Returns:
            DataFrame with added temporal features, in the caller's row order
            and with the caller's index
        """
        if not self.is_fitted_:
            raise ValueError("AutoTemporalFeatures not fitted. Call fit() first.")

        df = data.copy()

        # Ensure timestamp is datetime
        if not pd.api.types.is_datetime64_any_dtype(df[self.timestamp_col]):
            df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col])

        # Lags and rolling windows need time order; a stable sort keeps equal
        # timestamps in the caller's order. `order` remembers where each row
        # came from, so the result can be put back in that order at the end.
        order = df[self.timestamp_col].argsort(kind="stable")
        df = df.iloc[order]

        # 1. Lag features
        for lag in self.selected_lags_:
            df[f"{self.target_col}_lag_{lag}"] = df[self.target_col].shift(lag)

        # Every target-derived feature on row t uses values up to t-1 only.
        # Without the shift, rolling stats and EMAs include y_t itself, which
        # leaks the target into its own features.
        past = df[self.target_col].shift(1)

        # 2. Rolling statistics over the previous `window` observations
        for window in self.rolling_windows:
            rolling = past.rolling(window=window, min_periods=1)
            df[f"{self.target_col}_rolling_mean_{window}"] = rolling.mean()
            df[f"{self.target_col}_rolling_std_{window}"] = rolling.std()
            df[f"{self.target_col}_rolling_min_{window}"] = rolling.min()
            df[f"{self.target_col}_rolling_max_{window}"] = rolling.max()

        # 3. Exponential moving averages of past values. The span is only a
        # smoothing constant, so every span is defined even for a short batch;
        # dropping some would give a scoring batch different columns.
        for span in [7, 14, 30]:
            df[f"{self.target_col}_ema_{span}"] = past.ewm(span=span, adjust=False).mean()

        # 4. Seasonal decomposition is NOT used as a feature: STL is two-sided
        # (each component depends on later observations) and
        # trend + seasonal + residual reconstructs y_t exactly. The decomposer
        # is still used by analyze() to report trend and seasonal strength.

        # 5. Calendar features
        df = self._add_calendar_features(df)

        # 6. Cyclical encoding
        df = self._add_cyclical_features(df)

        # 7. Holiday features (if enabled)
        if self.include_holidays and self.holiday_calendar is not None:
            holiday_features = self.holiday_calendar.generate_features(df[self.timestamp_col])
            for col in holiday_features.columns:
                df[col] = holiday_features[col].values

        # `order` maps sorted rows back to input positions; invert it to undo the sort.
        return df.iloc[np.argsort(order, kind="stable")]

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step.

        Args:
            data: DataFrame with time-series data

        Returns:
            DataFrame with added temporal features
        """
        self.fit(data)
        return self.transform(data)

    def _add_calendar_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add calendar-based features."""
        df = data.copy()
        ts = df[self.timestamp_col]

        df["day_of_week"] = ts.dt.dayofweek
        df["day_of_month"] = ts.dt.day
        df["day_of_year"] = ts.dt.dayofyear
        df["week_of_year"] = ts.dt.isocalendar().week
        df["month"] = ts.dt.month
        df["quarter"] = ts.dt.quarter
        df["year"] = ts.dt.year

        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_month_start"] = ts.dt.is_month_start.astype(int)
        df["is_month_end"] = ts.dt.is_month_end.astype(int)
        df["is_quarter_start"] = ts.dt.is_quarter_start.astype(int)
        df["is_quarter_end"] = ts.dt.is_quarter_end.astype(int)
        df["is_year_start"] = ts.dt.is_year_start.astype(int)
        df["is_year_end"] = ts.dt.is_year_end.astype(int)

        # Hour and minute for intraday data
        if self._intraday:
            df["hour"] = ts.dt.hour
            df["minute"] = ts.dt.minute

        return df

    def _add_cyclical_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add cyclical encoding (sin/cos) for periodic features."""
        df = data.copy()

        # Day of week (0-6)
        if "day_of_week" in df.columns:
            df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
            df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # Month (1-12)
        if "month" in df.columns:
            df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
            df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

        # Day of year (1-365)
        if "day_of_year" in df.columns:
            df["day_of_year_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
            df["day_of_year_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

        # Hour (0-23) for intraday data
        if self._intraday:
            df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
            df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

        return df

    def get_feature_names(self) -> List[str]:
        """Get names of all generated features.

        Returns:
            List of feature names
        """
        if not self.is_fitted_:
            raise ValueError("AutoTemporalFeatures not fitted. Call fit() first.")

        feature_names = []

        # Lag features
        feature_names.extend([f"{self.target_col}_lag_{lag}" for lag in self.selected_lags_])

        # Rolling features
        for window in self.rolling_windows:
            feature_names.extend(
                [
                    f"{self.target_col}_rolling_mean_{window}",
                    f"{self.target_col}_rolling_std_{window}",
                    f"{self.target_col}_rolling_min_{window}",
                    f"{self.target_col}_rolling_max_{window}",
                ]
            )

        # EMA features
        for span in [7, 14, 30]:
            feature_names.append(f"{self.target_col}_ema_{span}")

        # Calendar features
        feature_names.extend(
            [
                "day_of_week",
                "day_of_month",
                "day_of_year",
                "week_of_year",
                "month",
                "quarter",
                "year",
                "is_weekend",
                "is_month_start",
                "is_month_end",
                "is_quarter_start",
                "is_quarter_end",
                "is_year_start",
                "is_year_end",
            ]
        )
        if self._intraday:
            feature_names.extend(["hour", "minute"])

        # Cyclical features
        feature_names.extend(
            [
                "day_of_week_sin",
                "day_of_week_cos",
                "month_sin",
                "month_cos",
                "day_of_year_sin",
                "day_of_year_cos",
            ]
        )
        if self._intraday:
            feature_names.extend(["hour_sin", "hour_cos"])

        # Holiday features
        if self.include_holidays:
            feature_names.extend(
                [
                    "is_holiday",
                    "is_custom_event",
                    "days_to_next_holiday",
                    "days_since_last_holiday",
                    "is_major_holiday",
                ]
            )

        return feature_names
