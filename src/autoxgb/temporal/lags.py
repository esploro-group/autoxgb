"""Automatic lag selection for time-series features."""

from typing import List, Optional, Union, cast

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf


def _strongest_lags(selected: List[int], values: np.ndarray) -> List[int]:
    """Keep the ten strongest correlations, breaking ties in favor of earlier lags."""
    if len(selected) <= 10:
        return selected
    ranked = sorted(selected, key=lambda lag: abs(values[lag]), reverse=True)
    return sorted(ranked[:10])


class AutoLagSelector:
    """Automatically select optimal lags for time-series features.

    Uses statistical methods (ACF, PACF) to identify significant lags.

    Args:
        max_lags: Maximum number of lags to consider
        method: Method for lag selection ('auto', 'acf', 'pacf', 'both').
            ACF and PACF each contribute at most 10 significant lags, ranked by absolute correlation.
        significance_level: Significance level for statistical tests
        min_lags: Minimum number of lags to include. It is capped at ``max_lags``, so
            ``AutoLagSelector(max_lags=3, min_lags=10)`` is accepted and selects at most
            3 filler lags
        seasonal_period: Seasonal period (e.g., 7 for weekly, 12 for monthly)
        include_seasonal_lags: Whether to add multiples of ``seasonal_period`` (up to
            three, within ``max_lags``) to the selected lags. It only has an effect when
            ``method="auto"``; the 'acf', 'pacf' and 'both' methods never add seasonal
            lags. Series shorter than 15 points use a fixed fallback that ignores it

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

        # A negative seasonal_period would select negative lags, i.e.
        # features built from future values of the target (look-ahead).
        for name, value in (("max_lags", max_lags), ("min_lags", min_lags)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        if seasonal_period is not None and (
            isinstance(seasonal_period, bool)
            or not isinstance(seasonal_period, (int, np.integer))
            or seasonal_period < 1
        ):
            raise ValueError(
                f"seasonal_period must be None or an integer >= 1, got {seasonal_period!r}"
            )
        if (
            isinstance(significance_level, bool)
            or not isinstance(significance_level, (int, float, np.integer, np.floating))
            or not 0 < significance_level < 1
        ):
            raise ValueError(
                "significance_level must be a number with 0 < value < 1, "
                f"got {significance_level!r}"
            )

        self.max_lags = int(max_lags)
        self.min_lags = int(min_lags)
        self.seasonal_period = None if seasonal_period is None else int(seasonal_period)

    def fit(self, data: Union[pd.Series, np.ndarray]) -> "AutoLagSelector":
        """Fit lag selector to data.

        Args:
            data: Time-series data

        Returns:
            self
        """
        self.acf_values_ = None
        self.pacf_values_ = None

        if isinstance(data, pd.Series):
            data = cast(np.ndarray, data.values)

        # Dropping interior gaps would shorten the periods measured by ACF and PACF.
        if np.isnan(data).any():
            filled = pd.Series(data).interpolate(limit_area="inside").dropna()
            data = cast(np.ndarray, filled.to_numpy())

        # Adjust max_lags for short series
        # PACF needs at least nlags + 1 points, so use len(data) // 2 for safety
        adjusted_max_lags = min(self.max_lags, max(1, len(data) // 2 - 1))

        if len(data) < 15:  # Need at least 15 points for reliable ACF/PACF
            # For very short series, use simple default lags
            defaults = [1]
            if len(data) > 2 and self.max_lags >= 2:
                defaults.append(2)
            if (
                len(data) > 4
                and self.seasonal_period
                and self.seasonal_period < len(data)
                and self.seasonal_period <= self.max_lags
            ):
                defaults.append(self.seasonal_period)
            # A lag of len(data) or more has no history to read from.
            self.selected_lags_ = [
                lag for lag in self._ensure_min_lags(defaults) if lag < len(data)
            ] or [1]
            self._check_lags()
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

        self.selected_lags_ = [
            lag for lag in self._ensure_min_lags(self.selected_lags_) if lag < len(data)
        ] or [1]
        self._check_lags()
        self.is_fitted_ = True
        return self

    def _check_lags(self) -> None:
        """Backstop: a lag below 1 would read the target's current or future values."""
        bad = [lag for lag in self.selected_lags_ if int(lag) != lag or lag < 1]
        if bad:
            raise RuntimeError(f"selected non-positive or non-integer lags {bad}")

    def _ensure_min_lags(self, lags: List[int]) -> List[int]:
        """Keep selected lags and fill any shortfall with the smallest missing lags."""
        selected = set(lags)
        minimum = min(self.min_lags, self.max_lags)
        for lag in range(1, minimum + 1):
            if len(selected) >= minimum:
                break
            selected.add(lag)
        return sorted(selected)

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
                fallback = [1, self.seasonal_period]
            else:
                fallback = [1, 2, 3]
            selected = [lag for lag in fallback if lag <= self.max_lags] or [1]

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

        return _strongest_lags(selected, acf_vals)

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

        return _strongest_lags(selected, pacf_vals)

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
