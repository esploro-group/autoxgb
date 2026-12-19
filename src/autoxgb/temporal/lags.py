"""Automatic lag selection for time-series features."""

from typing import List, Optional, Union, cast

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf


class AutoLagSelector:
    """Automatically select optimal lags for time-series features.

    Uses statistical methods (ACF, PACF) to identify significant lags.

    Args:
        max_lags: Maximum number of lags to consider
        selection_method: Method for lag selection ('auto', 'acf', 'pacf', 'both')
        significance_level: Significance level for statistical tests
        min_lags: Minimum number of lags to include
        seasonal_period: Seasonal period (e.g., 7 for weekly, 12 for monthly)

    Example:
        >>> selector = AutoLagSelector(max_lags=30, seasonal_period=7)
        >>> selector.fit(sales_data)
        >>> selected_lags = selector.selected_lags_
        >>> lag_features = selector.transform(data)
    """

    def __init__(
        self,
        max_lags: int = 30,
        method: str = "auto",
        significance_level: float = 0.05,
        min_lags: int = 1,
        seasonal_period: Optional[int] = None,
        include_seasonal_lags: bool = True,
    ):
        # Validate lag parameters
        if max_lags < 1:
            raise ValueError("max_lags must be at least 1")

        if min_lags < 1:
            raise ValueError("min_lags must be at least 1")

        if min_lags > max_lags:
            raise ValueError("min_lags must not exceed max_lags")

        if not 0 < significance_level < 1:
            raise ValueError("significance_level must be between 0 and 1")

        if seasonal_period is not None:
            if (
                isinstance(seasonal_period, bool)
                or not isinstance(seasonal_period, (int, np.integer))
                or seasonal_period < 2
            ):
                raise ValueError("seasonal_period must be an integer of at least 2")

        self.max_lags = max_lags
        self.method = method
        self.significance_level = significance_level
        self.min_lags = min_lags
        self.seasonal_period = seasonal_period
        self.include_seasonal_lags = include_seasonal_lags

        self.is_fitted_ = False
        self.selected_lags_: List[int] = []
        self.acf_values_: Optional[np.ndarray] = None
        self.pacf_values_: Optional[np.ndarray] = None

        # Validate method
        valid_methods = ["auto", "acf", "pacf", "both"]
        if method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got '{method}'")

    def fit(self, data: Union[pd.Series, np.ndarray]) -> "AutoLagSelector":
        """Fit lag selector to data.

        Args:
            data: Time-series data

        Returns:
            self
        """
        if isinstance(data, pd.Series):
            data = cast(np.ndarray, data.values)

        # Remove NaN values
        data = data[~np.isnan(data)]

        # Adjust max_lags for short series
        # PACF needs at least nlags + 1 points, so use len(data) // 2 for safety
        adjusted_max_lags = min(self.max_lags, max(1, len(data) // 2 - 1))

        if len(data) < 15:
            # Respect minimum lags without exceeding available history
            n_lags = min(
                max(2, self.min_lags),
                self.max_lags,
                len(data) - 1,
            )

            self.selected_lags_ = list(range(1, n_lags + 1))

            if (
                len(data) > 4
                and self.seasonal_period is not None
                and self.seasonal_period < len(data)
            ):
                self.selected_lags_.append(self.seasonal_period)

            self.selected_lags_ = sorted(set(self.selected_lags_))

            assert all(
                isinstance(lag, (int, np.integer)) and lag > 0 for lag in self.selected_lags_
            ), "All selected lags must be positive integers"

            self.is_fitted_ = True
            return self

        # Calculate ACF and PACF
        self.acf_values_ = acf(data, nlags=adjusted_max_lags, alpha=self.significance_level)
        self.pacf_values_ = pacf(data, nlags=adjusted_max_lags, alpha=self.significance_level)

        # Select lags based on method
        if self.method == "auto":
            self.selected_lags_ = self._auto_select_lags()
        elif self.method == "acf":
            self.selected_lags_ = self._select_from_acf()
        elif self.method == "pacf":
            self.selected_lags_ = self._select_from_pacf()
        elif self.method == "both":
            acf_lags = self._select_from_acf()
            pacf_lags = self._select_from_pacf()
            self.selected_lags_ = sorted(list(set(acf_lags + pacf_lags)))

        # Ensure minimum lags
        if len(self.selected_lags_) < self.min_lags:
            self.selected_lags_ = list(range(1, self.min_lags + 1))

        assert all(isinstance(lag, (int, np.integer)) and lag > 0 for lag in self.selected_lags_), (
            "All selected lags must be positive integers"
        )

        self.is_fitted_ = True
        return self

    def _auto_select_lags(self) -> List[int]:
        """Automatically select lags using combined ACF/PACF strategy."""
        selected = []

        # Get significant lags from ACF
        acf_lags = self._select_from_acf()
        selected.extend(acf_lags)

        # Get significant lags from PACF
        pacf_lags = self._select_from_pacf()
        selected.extend(pacf_lags)

        # Add seasonal lags if specified
        if self.seasonal_period and self.include_seasonal_lags:
            seasonal_lags = [
                self.seasonal_period,
                2 * self.seasonal_period,
                3 * self.seasonal_period,
            ]

            seasonal_lags = [lag for lag in seasonal_lags if lag <= self.max_lags]
            selected.extend(seasonal_lags)

        # Remove duplicates and sort
        selected = sorted(list(set(selected)))

        # If no significant lags found, use default strategy
        if len(selected) == 0:
            if self.seasonal_period:
                selected = [1, self.seasonal_period]
            else:
                selected = [1, 2, 3]

        return selected

    def _select_from_acf(self) -> List[int]:
        """Select lags based on ACF significance."""
        if self.acf_values_ is None:
            return []

        selected = []

        # ACF returns (values, confint) when alpha is specified
        if isinstance(self.acf_values_, tuple):
            acf_vals, confint = self.acf_values_
        else:
            acf_vals = self.acf_values_
            # Calculate confidence interval manually
            n = len(acf_vals)
            confidence_threshold = stats.norm.ppf(1 - self.significance_level / 2) / np.sqrt(n)
            confint = None

        # Check each lag for significance
        for lag in range(1, len(acf_vals)):
            if confint is not None:
                # Check if confidence interval excludes zero (significant)
                # If both bounds are positive or both negative, it's significant
                if (confint[lag][0] > 0 and confint[lag][1] > 0) or (
                    confint[lag][0] < 0 and confint[lag][1] < 0
                ):
                    selected.append(lag)
            else:
                # Check if ACF exceeds threshold
                if abs(acf_vals[lag]) > confidence_threshold:
                    selected.append(lag)

        return selected[:10]  # Limit to top 10 lags

    def _select_from_pacf(self) -> List[int]:
        """Select lags based on PACF significance."""
        if self.pacf_values_ is None:
            return []

        selected = []

        # PACF returns (values, confint) when alpha is specified
        if isinstance(self.pacf_values_, tuple):
            pacf_vals, confint = self.pacf_values_
        else:
            pacf_vals = self.pacf_values_
            # Calculate confidence interval manually
            n = len(pacf_vals)
            confidence_threshold = stats.norm.ppf(1 - self.significance_level / 2) / np.sqrt(n)
            confint = None

        # Check each lag for significance
        for lag in range(1, len(pacf_vals)):
            if confint is not None:
                # Check if confidence interval excludes zero (significant)
                # If both bounds are positive or both negative, it's significant
                if (confint[lag][0] > 0 and confint[lag][1] > 0) or (
                    confint[lag][0] < 0 and confint[lag][1] < 0
                ):
                    selected.append(lag)
            else:
                # Check if PACF exceeds threshold
                if abs(pacf_vals[lag]) > confidence_threshold:
                    selected.append(lag)

        return selected[:10]  # Limit to top 10 lags

    def transform(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Generate lag features for target column.

        Args:
            data: DataFrame with time-series data
            target_col: Name of target column

        Returns:
            DataFrame with added lag features
        """
        if not self.is_fitted_:
            raise ValueError("Selector not fitted. Call fit() first.")

        df = data.copy()

        # Generate lag features
        for lag in self.selected_lags_:
            df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)

        return df

    def fit_transform(self, data: pd.DataFrame, target_col: str) -> pd.DataFrame:
        """Fit selector and generate lag features.

        Args:
            data: DataFrame with time-series data
            target_col: Name of target column

        Returns:
            DataFrame with added lag features
        """
        self.fit(data[target_col])
        return self.transform(data, target_col)

    def get_feature_names(self, target_col: str) -> List[str]:
        """Get names of generated lag features.

        Args:
            target_col: Name of target column

        Returns:
            List of lag feature names
        """
        return [f"{target_col}_lag_{lag}" for lag in self.selected_lags_]

    def get_acf_values(self) -> Optional[np.ndarray]:
        """Get ACF values computed during fit.

        Returns:
            Array of ACF values, or None if the series was too short to compute them

        Raises:
            ValueError: If not fitted
        """
        if not self.is_fitted_:
            raise ValueError("Selector not fitted. Call fit() first.")

        # Extract just the values if tuple
        if isinstance(self.acf_values_, tuple):
            return self.acf_values_[0]
        return self.acf_values_

    def get_pacf_values(self) -> Optional[np.ndarray]:
        """Get PACF values computed during fit.

        Returns:
            Array of PACF values, or None if the series was too short to compute them

        Raises:
            ValueError: If not fitted
        """
        if not self.is_fitted_:
            raise ValueError("Selector not fitted. Call fit() first.")

        # Extract just the values if tuple
        if isinstance(self.pacf_values_, tuple):
            return self.pacf_values_[0]
        return self.pacf_values_
