"""Temporal forecasting with prediction intervals."""

from numbers import Real
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from scipy.stats import norm
from xgboost import XGBRegressor

from autoxgb.temporal.features import AutoTemporalFeatures

_FREQ_MAP = {"D": "D", "H": "h", "T": "min", "M": "MS", "W": "W", "Q": "QS", "Y": "YS"}


class TemporalForecaster:
    """Multi-horizon forecasting with prediction intervals.

    Wrapper around XGBoost with temporal feature engineering and
    prediction interval support via quantile regression.

    Args:
        horizon: Forecast horizon (number of steps ahead)
        frequency: Data frequency ('D', 'H', etc.)
        use_exog: Whether to use exogenous variables
        quantiles: Two increasing prediction interval bounds strictly between 0 and 1
        n_estimators: Number of boosting rounds
        **xgb_params: Additional XGBoost parameters

    Example:
        >>> forecaster = TemporalForecaster(horizon=30, frequency='D')
        >>> forecaster.fit(data, timestamp_col='date', target_col='sales')
        >>> forecast = forecaster.predict(return_intervals=True)
    """

    def __init__(
        self,
        horizon: int = 1,
        frequency: str = "D",
        use_exog: bool = False,
        quantiles: Optional[Union[List[float], Tuple[float, float]]] = None,
        n_estimators: int = 100,
        **xgb_params,
    ):
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
        if (
            isinstance(n_estimators, bool)
            or not isinstance(n_estimators, (int, np.integer))
            or n_estimators < 1
        ):
            raise ValueError(f"n_estimators must be an integer >= 1, got {n_estimators!r}")
        try:
            to_offset(_FREQ_MAP.get(frequency, frequency))
        except (ValueError, TypeError):
            raise ValueError(
                "frequency must be a pandas frequency alias such as "
                f"D, H, W or M, got {frequency!r}"
            ) from None
        self.horizon = horizon
        self.frequency = frequency
        self.use_exog = use_exog
        if quantiles is None:
            quantiles = [0.025, 0.975]  # 95% interval
        if (
            not isinstance(quantiles, (list, tuple))
            or len(quantiles) != 2
            or any(isinstance(q, bool) or not isinstance(q, Real) for q in quantiles)
            or not 0 < quantiles[0] < quantiles[1] < 1
        ):
            raise ValueError(
                f"quantiles must be two numbers with 0 < lower < upper < 1, got {quantiles!r}"
            )
        self.quantiles = list(quantiles)
        self.n_estimators = n_estimators
        self.xgb_params = xgb_params

        # Components
        self.temporal_features: Optional[AutoTemporalFeatures] = None
        self.model_point: Optional[XGBRegressor] = None
        self.model_lower: Optional[XGBRegressor] = None
        self.model_upper: Optional[XGBRegressor] = None

        # Fitted attributes
        self.is_fitted_ = False
        self.timestamp_col_: Optional[str] = None
        self.target_col_: Optional[str] = None
        self.exog_cols_: List[str] = []
        self.feature_cols_: List[str] = []

        # Store training data for recursive forecasting
        self._last_train_data: Optional[pd.DataFrame] = None
        self._last_engineered_data: Optional[pd.DataFrame] = None

    def fit(
        self,
        data: pd.DataFrame,
        timestamp_col: str,
        target_col: str,
        exog_cols: Optional[List[str]] = None,
    ) -> "TemporalForecaster":
        """Fit forecaster to data.

        Args:
            data: DataFrame with time-series data
            timestamp_col: Name of timestamp column
            target_col: Name of target column
            exog_cols: List of exogenous variable columns

        Returns:
            self
        """
        self.timestamp_col_ = timestamp_col
        self.target_col_ = target_col
        self.exog_cols_ = exog_cols or []

        # The forecaster never exposes the caller's index, and `transform` now keeps
        # it; a duplicated index would make `loc` align more than one row per X row.
        data = data.reset_index(drop=True)

        # Store a copy for forecasting
        self._last_train_data = data.copy()

        # Initialize temporal feature engineering
        self.temporal_features = AutoTemporalFeatures(
            timestamp_col=timestamp_col,
            target_col=target_col,
            frequency=self.frequency,
        )

        # Generate features
        data_engineered = self.temporal_features.fit_transform(data)
        self._last_engineered_data = data_engineered.copy()

        # Get feature columns (exclude target and timestamp)
        temporal_feature_names = self.temporal_features.get_feature_names()
        self.feature_cols_ = [
            col
            for col in temporal_feature_names
            if col in data_engineered.columns and col != target_col
        ]

        # Add exogenous variables
        if self.use_exog and self.exog_cols_:
            self.feature_cols_.extend(self.exog_cols_)

        # Prepare training data (remove rows with NaN from lagging)
        X_all = data_engineered[self.feature_cols_]
        X = X_all.dropna()
        if len(X) < max(10, len(X_all) // 2):
            # Short series: long lags / rolling windows are undefined for most rows.
            # Keep only features that exist for at least 80% of the series.
            self.feature_cols_ = [c for c in self.feature_cols_ if X_all[c].notna().mean() >= 0.8]
            X = X_all[self.feature_cols_].dropna()
        if len(X) == 0 or not self.feature_cols_:
            raise ValueError(f"Series too short ({len(data)} rows) to build temporal features")
        y = data_engineered.loc[X.index, target_col]

        X = self._coerce_numeric(X)

        # Fit point forecast model
        self.model_point = XGBRegressor(
            n_estimators=self.n_estimators,
            objective="reg:squarederror",
            **self.xgb_params,
        )
        self.model_point.fit(X, y)

        # Fit quantile models for prediction intervals
        self.model_lower = XGBRegressor(
            n_estimators=self.n_estimators,
            objective="reg:quantileerror",
            quantile_alpha=self.quantiles[0],
            **self.xgb_params,
        )
        self.model_lower.fit(X, y)

        self.model_upper = XGBRegressor(
            n_estimators=self.n_estimators,
            objective="reg:quantileerror",
            quantile_alpha=self.quantiles[1],
            **self.xgb_params,
        )
        self.model_upper.fit(X, y)

        self.is_fitted_ = True

        return self

    def predict(
        self,
        steps: Optional[int] = None,
        last_data: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
        return_intervals: bool = False,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """Generate multi-step forecast using recursive prediction.

        Args:
            steps: Number of steps to forecast (defaults to the forecaster's
                ``horizon`` when not given)
            last_data: Recent data for generating lags (uses training data if None)
            exog_future: Future values of exogenous variables
            return_intervals: Whether to return prediction intervals

        Returns:
            Forecasts (if return_intervals=False) or dict with:
                - point_forecast: Point predictions
                - lower_bound: Lower bound of interval
                - upper_bound: Upper bound of interval
        """
        if (
            not self.is_fitted_
            or self.temporal_features is None
            or self.model_point is None
            or self.model_lower is None
            or self.model_upper is None
            or self.timestamp_col_ is None
            or self._last_train_data is None
        ):
            raise ValueError("Forecaster not fitted. Call fit() first.")
        if steps is None:
            steps = self.horizon
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError(f"steps must be an integer >= 1, got {steps!r}")
        if self.use_exog and self.exog_cols_:
            if exog_future is None:
                raise ValueError(
                    "exog_future is required when the forecaster is fitted with exogenous columns"
                )
            missing_columns = [
                column for column in self.exog_cols_ if column not in exog_future.columns
            ]
            if missing_columns:
                raise ValueError(
                    "exog_future is missing exogenous columns: " + ", ".join(missing_columns)
                )
            if len(exog_future) < steps:
                raise ValueError(f"exog_future needs at least {steps} rows; got {len(exog_future)}")
        temporal_features = self.temporal_features
        model_point, model_lower, model_upper = (
            self.model_point,
            self.model_lower,
            self.model_upper,
        )
        timestamp_col: str = self.timestamp_col_

        # Use last training data if no data provided
        if last_data is None:
            last_data = self._last_train_data.copy()
        else:
            last_data = last_data.copy()

        # Initialize forecast arrays
        point_forecast = np.zeros(steps)
        lower_bound = np.zeros(steps)
        upper_bound = np.zeros(steps)

        working_data = last_data.copy()
        working_data[self.timestamp_col_] = pd.to_datetime(working_data[self.timestamp_col_])
        working_data = working_data.sort_values(timestamp_col).reset_index(drop=True)
        future_timestamps = self._future_timestamps(working_data[self.timestamp_col_], steps)

        # Recursive forecasting: append the next timestamp with an unknown
        # target, build its features with the same transform used in fit()
        # (so training and prediction features cannot drift apart), predict,
        # then feed the prediction back in as history for the next step.
        for i, future_ts in enumerate(future_timestamps):
            new_row = pd.DataFrame(
                {
                    self.timestamp_col_: [future_ts],
                    self.target_col_: [np.nan],
                }
            )
            if exog_future is not None and i < len(exog_future):
                for col in self.exog_cols_:
                    if col in exog_future.columns:
                        new_row[col] = exog_future.iloc[i][col]
            working_data = pd.concat([working_data, new_row], ignore_index=True)

            engineered = temporal_features.transform(working_data)
            features = self._coerce_numeric(engineered[self.feature_cols_].iloc[[-1]])
            features = features.astype(float)

            point = float(model_point.predict(features)[0])
            lower = float(model_lower.predict(features)[0])
            upper = float(model_upper.predict(features)[0])
            # Quantile models are fitted independently and can cross.
            point_forecast[i] = point
            lower_bound[i] = min(lower, upper, point)
            upper_bound[i] = max(lower, upper, point)

            working_data.loc[working_data.index[-1], self.target_col_] = point

        if return_intervals:
            return {
                "point_forecast": point_forecast,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "timestamps": future_timestamps.to_numpy(),
            }
        else:
            return point_forecast

    def _future_timestamps(self, history: pd.Series, steps: int) -> pd.DatetimeIndex:
        """Timestamps for the next `steps` periods, following the data's own spacing.

        The frequency is inferred from the most recent observations (so weekly
        data dated on Fridays stays on Fridays); `self.frequency` is the fallback.
        """
        inferred = None
        if len(history) >= 3:
            try:
                inferred = pd.infer_freq(pd.DatetimeIndex(history.iloc[-10:]))
            except (TypeError, ValueError):
                inferred = None
        offset = to_offset(inferred or _FREQ_MAP.get(self.frequency, self.frequency))
        last_timestamp = history.max()
        return pd.date_range(start=last_timestamp + offset, periods=steps, freq=offset)

    @staticmethod
    def _coerce_numeric(X: pd.DataFrame) -> pd.DataFrame:
        """Convert object columns (e.g. Python bools from holiday flags) to numbers."""
        X = X.copy()
        for col in X.columns:
            if X[col].dtype == "object":
                try:
                    X[col] = X[col].astype(bool).astype(int)
                except Exception:
                    X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)
        return X

    def predict_proba(
        self,
        steps: Optional[int] = None,
        last_data: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
        n_samples: int = 100,
    ) -> np.ndarray:
        """Generate probabilistic forecast via sampling.

        Args:
            steps: Number of steps to forecast (defaults to the forecaster's
                ``horizon`` when not given)
            last_data: Recent data for generating lags
            exog_future: Future values of exogenous variables
            n_samples: Number of samples to generate (integer >= 1). The spread
                is derived from the forecaster's configured ``quantiles``.

        Returns:
            Array of shape (n_samples, steps) with forecast samples
        """
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, (int, np.integer))
            or n_samples < 1
        ):
            raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}")
        if not self.is_fitted_:
            raise ValueError("Forecaster not fitted. Call fit() first.")
        if steps is None:
            steps = self.horizon

        # Get prediction intervals
        result = self.predict(
            steps=steps,
            last_data=last_data,
            exog_future=exog_future,
            return_intervals=True,
        )

        point = result["point_forecast"]
        lower = result["lower_bound"]
        upper = result["upper_bound"]

        # Generate samples assuming normal distribution between quantiles
        z_width = norm.ppf(self.quantiles[1]) - norm.ppf(self.quantiles[0])
        samples = np.zeros((n_samples, steps))
        for i in range(steps):
            # Std from the interval width in standard deviations of the configured quantiles
            std_estimate = (upper[i] - lower[i]) / z_width
            samples[:, i] = np.random.normal(point[i], std_estimate, n_samples)

        return samples

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from point forecast model.

        Returns:
            DataFrame with feature importances
        """
        if not self.is_fitted_ or self.model_point is None:
            raise ValueError("Forecaster not fitted. Call fit() first.")

        importance = pd.DataFrame(
            {
                "feature": self.feature_cols_,
                "importance": self.model_point.feature_importances_,
            }
        )

        return importance.sort_values("importance", ascending=False)
