"""Specialized metrics for time-series forecasting."""

from typing import Dict, Optional, Union, cast

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class TemporalMetrics:
    """Calculate specialized metrics for time-series forecasting.

    Includes scale-independent metrics like MASE and SMAPE.

    Example:
        >>> metrics = TemporalMetrics()
        >>> scores = metrics.calculate_all(y_true, y_pred, y_train)
        >>> print(f"MASE: {scores['mase']:.3f}")
        >>> print(f"SMAPE: {scores['smape']:.3f}")
    """

    @staticmethod
    def _naive_seasonal_errors(y_train: np.ndarray, seasonal_period: int) -> np.ndarray:
        """Return in-sample seasonal naive forecast errors after validating inputs."""
        if seasonal_period < 1:
            raise ValueError(f"seasonal_period must be >= 1, got {seasonal_period}")
        if len(y_train) <= seasonal_period:
            raise ValueError(
                f"y_train length ({len(y_train)}) must be greater than seasonal_period ({seasonal_period})"
            )
        return y_train[seasonal_period:] - y_train[:-seasonal_period]

    @staticmethod
    def mase(
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
        y_train: Union[np.ndarray, pd.Series],
        seasonal_period: int = 1,
    ) -> float:
        """Calculate Mean Absolute Scaled Error (MASE).

        MASE is scale-independent and measures error relative to naive forecast.

        Args:
            y_true: True values
            y_pred: Predicted values
            y_train: Training values (for scaling)
            seasonal_period: Seasonal period for naive forecast

        Returns:
            MASE score (lower is better, < 1 means better than naive)
        """
        if isinstance(y_true, pd.Series):
            y_true = cast(np.ndarray, y_true.values)
        if isinstance(y_pred, pd.Series):
            y_pred = cast(np.ndarray, y_pred.values)
        if isinstance(y_train, pd.Series):
            y_train = cast(np.ndarray, y_train.values)

        # Calculate MAE of forecast
        mae_forecast = np.mean(np.abs(y_true - y_pred))

        # Calculate MAE of naive forecast on training data
        naive_errors = TemporalMetrics._naive_seasonal_errors(y_train, seasonal_period)
        mae_naive = np.mean(np.abs(naive_errors))

        # Avoid division by zero
        if mae_naive == 0:
            return float("inf") if mae_forecast > 0 else 0.0

        return float(mae_forecast / mae_naive)

    @staticmethod
    def smape(
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
    ) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error (SMAPE).

        SMAPE is bounded between 0 and 200%.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            SMAPE score (0-200%, lower is better)
        """
        if isinstance(y_true, pd.Series):
            y_true = cast(np.ndarray, y_true.values)
        if isinstance(y_pred, pd.Series):
            y_pred = cast(np.ndarray, y_pred.values)

        numerator = np.abs(y_true - y_pred)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2

        # Handle zero denominator
        mask = denominator != 0
        if not np.any(mask):
            return 0.0

        smape_values = numerator[mask] / denominator[mask]
        return float(100 * np.mean(smape_values))

    @staticmethod
    def mape(
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
    ) -> float:
        """Calculate Mean Absolute Percentage Error (MAPE).

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MAPE score (percentage, lower is better)
        """
        if isinstance(y_true, pd.Series):
            y_true = cast(np.ndarray, y_true.values)
        if isinstance(y_pred, pd.Series):
            y_pred = cast(np.ndarray, y_pred.values)

        # Avoid division by zero
        mask = y_true != 0
        if not np.any(mask):
            return float("inf")

        mape_values = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])
        return float(100 * np.mean(mape_values))

    @staticmethod
    def rmsse(
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
        y_train: Union[np.ndarray, pd.Series],
        seasonal_period: int = 1,
    ) -> float:
        """Calculate Root Mean Squared Scaled Error (RMSSE).

        Similar to MASE but uses RMSE instead of MAE.

        Args:
            y_true: True values
            y_pred: Predicted values
            y_train: Training values (for scaling)
            seasonal_period: Seasonal period

        Returns:
            RMSSE score (lower is better, < 1 means better than naive)
        """
        if isinstance(y_true, pd.Series):
            y_true = cast(np.ndarray, y_true.values)
        if isinstance(y_pred, pd.Series):
            y_pred = cast(np.ndarray, y_pred.values)
        if isinstance(y_train, pd.Series):
            y_train = cast(np.ndarray, y_train.values)

        # Calculate RMSE of forecast
        mse_forecast = np.mean((y_true - y_pred) ** 2)
        rmse_forecast = np.sqrt(mse_forecast)

        # Calculate RMSE of naive forecast on training data
        naive_errors = TemporalMetrics._naive_seasonal_errors(y_train, seasonal_period)
        mse_naive = np.mean(naive_errors**2)
        rmse_naive = np.sqrt(mse_naive)

        # Avoid division by zero
        if rmse_naive == 0:
            return float("inf") if rmse_forecast > 0 else 0.0

        return float(rmse_forecast / rmse_naive)

    @staticmethod
    def forecast_bias(
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
    ) -> float:
        """Calculate forecast bias (mean error).

        Positive bias = over-forecasting
        Negative bias = under-forecasting

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Forecast bias
        """
        if isinstance(y_true, pd.Series):
            y_true = cast(np.ndarray, y_true.values)
        if isinstance(y_pred, pd.Series):
            y_pred = cast(np.ndarray, y_pred.values)

        return float(np.mean(y_pred - y_true))

    @staticmethod
    def prediction_interval_coverage(
        y_true: Union[np.ndarray, pd.Series],
        lower_bound: Union[np.ndarray, pd.Series],
        upper_bound: Union[np.ndarray, pd.Series],
    ) -> float:
        """Calculate prediction interval coverage.

        Percentage of actual values within the prediction interval.

        Args:
            y_true: True values
            lower_bound: Lower bound of prediction interval
            upper_bound: Upper bound of prediction interval

        Returns:
            Coverage percentage (0-100%)
        """
        if isinstance(y_true, pd.Series):
            y_true = cast(np.ndarray, y_true.values)
        if isinstance(lower_bound, pd.Series):
            lower_bound = cast(np.ndarray, lower_bound.values)
        if isinstance(upper_bound, pd.Series):
            upper_bound = cast(np.ndarray, upper_bound.values)

        within_interval = (y_true >= lower_bound) & (y_true <= upper_bound)
        coverage = np.mean(within_interval)

        return float(100 * coverage)

    def calculate_all(
        self,
        y_true: Union[np.ndarray, pd.Series],
        y_pred: Union[np.ndarray, pd.Series],
        y_train: Optional[Union[np.ndarray, pd.Series]] = None,
        seasonal_period: int = 1,
        lower_bound: Optional[Union[np.ndarray, pd.Series]] = None,
        upper_bound: Optional[Union[np.ndarray, pd.Series]] = None,
    ) -> Dict[str, float]:
        """Calculate all available metrics.

        Args:
            y_true: True values
            y_pred: Predicted values
            y_train: Training values (for scale-independent metrics)
            seasonal_period: Seasonal period
            lower_bound: Lower bound of prediction interval (optional)
            upper_bound: Upper bound of prediction interval (optional)

        Returns:
            Dictionary of all metrics
        """
        metrics = {}

        # Standard metrics
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
        metrics["rmse"] = float(np.sqrt(metrics["mse"]))
        metrics["r2"] = float(r2_score(y_true, y_pred))

        # Percentage errors
        metrics["mape"] = self.mape(y_true, y_pred)
        metrics["smape"] = self.smape(y_true, y_pred)

        # Scale-independent metrics (if training data provided)
        if y_train is not None:
            metrics["mase"] = self.mase(y_true, y_pred, y_train, seasonal_period)
            metrics["rmsse"] = self.rmsse(y_true, y_pred, y_train, seasonal_period)

        # Forecast bias
        metrics["bias"] = self.forecast_bias(y_true, y_pred)

        # Prediction interval coverage (if bounds provided)
        if lower_bound is not None and upper_bound is not None:
            metrics["interval_coverage"] = self.prediction_interval_coverage(
                y_true, lower_bound, upper_bound
            )

        return metrics

    def get_best_metric_for_task(self, has_training_data: bool = False) -> str:
        """Get recommended metric for forecasting task.

        Args:
            has_training_data: Whether training data is available

        Returns:
            Name of recommended metric
        """
        if has_training_data:
            return "mase"  # MASE is preferred when training data available
        else:
            return "smape"  # SMAPE is good when no training data
