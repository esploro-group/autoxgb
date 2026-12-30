"""Seasonality detection for time-series data."""

from math import isfinite
from typing import Any, Dict, List, Optional, Union, cast

import numpy as np
import pandas as pd
from scipy import signal
from statsmodels.tsa.stattools import acf


class SeasonalityDetector:
    """Detect seasonality patterns in time-series data.

    Uses multiple methods including FFT, ACF, and statistical tests.

    Args:
        max_period: Maximum seasonal period to detect
        min_period: Minimum seasonal period to detect
        significance_level: Accepted and stored for compatibility with the other
            temporal detectors. It is not currently used by the FFT/ACF
            thresholds, so changing it does not change detection results.

    Example:
        >>> detector = SeasonalityDetector()
        >>> results = detector.detect(sales_data, timestamp=dates)
        >>> print(f"Dominant period: {results['dominant_period']}")
        >>> print(f"Seasonality strength: {results['strength']}")
    """

    def __init__(
        self,
        min_period: int = 2,
        max_period: Optional[int] = None,
        significance_level: float = 0.05,
    ):
        if (
            isinstance(min_period, bool)
            or not isinstance(min_period, (int, np.integer))
            or min_period < 1
        ):
            raise ValueError("min_period must be an integer >= 1")
        if max_period is not None and (
            isinstance(max_period, bool)
            or not isinstance(max_period, (int, np.integer))
            or max_period < min_period
        ):
            raise ValueError("max_period must be an integer >= min_period")
        if (
            isinstance(significance_level, bool)
            or not isinstance(significance_level, (int, float, np.integer, np.floating))
            or not isfinite(significance_level)
            or not 0 < significance_level < 1
        ):
            raise ValueError(
                "significance_level must be a finite number between 0 and 1, "
                f"got {significance_level!r}"
            )

        self.min_period = int(min_period)
        self.max_period = int(max_period) if max_period is not None else None
        self.significance_level = significance_level

    def detect(
        self,
        data: Union[pd.Series, np.ndarray, List[float]],
        timestamp: Optional[pd.Series] = None,
        method: str = "auto",
    ) -> Dict[str, Any]:
        """Detect seasonality in data.

        Args:
            data: Time-series data, as a pandas Series, NumPy array or list of floats
            timestamp: Optional timestamps, one per observation, used only to infer frequency
            method: Detection method ('auto', 'fft', 'acf')

        Returns:
            Dictionary with detection results:
                - dominant_period: Main seasonal period
                - strength: Seasonality strength (0-1)
                - seasonality_type: 'additive' or 'multiplicative'
                - detected_periods: List of all detected periods
                - has_seasonality: Boolean indicator
                - frequency: Inferred pandas frequency, or None if unavailable
        """
        # Validate method
        valid_methods = ["auto", "fft", "acf"]
        if method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got '{method}'")

        data = np.asarray(data.values if isinstance(data, pd.Series) else data, dtype=float)

        frequency = None
        if timestamp is not None:
            if len(timestamp) != len(data):
                raise ValueError(
                    f"timestamp length ({len(timestamp)}) must match data length ({len(data)})"
                )
            if len(timestamp) >= 3:
                try:
                    frequency = pd.infer_freq(pd.DatetimeIndex(timestamp))
                except ValueError:
                    # Unparseable timestamps do not affect detection in observation units.
                    frequency = None

        # Dropping interior gaps would shorten the periods measured by FFT and ACF.
        if np.isnan(data).any():
            filled = pd.Series(data).interpolate(limit_area="inside").dropna()
            data = cast(np.ndarray, filled.to_numpy())

        if len(data) < self.min_period * 2 or np.std(data) < 1e-10:
            return self._no_seasonality_result(frequency)

        # Set max_period based on data length if not specified
        max_period = self.max_period if self.max_period is not None else min(len(data) // 2, 365)

        # Detect using selected method
        if method == "auto":
            fft_results = self._detect_fft(data, max_period)
            acf_results = self._detect_acf(data, max_period)

            # Combine results
            periods = list(set(fft_results["detected_periods"] + acf_results["detected_periods"]))
            periods = sorted(periods)

            if periods:
                dominant_period = fft_results["dominant_period"] or acf_results["dominant_period"]
                strength = max(fft_results["strength"], acf_results["strength"])
            else:
                return self._no_seasonality_result(frequency)

        elif method == "fft":
            fft_results = self._detect_fft(data, max_period)
            dominant_period = fft_results["dominant_period"]
            strength = fft_results["strength"]
            periods = fft_results["detected_periods"]

        elif method == "acf":
            acf_results = self._detect_acf(data, max_period)
            dominant_period = acf_results["dominant_period"]
            strength = acf_results["strength"]
            periods = acf_results["detected_periods"]

        # Determine seasonality type
        seasonality_type = self._determine_seasonality_type(data, dominant_period)

        # Additional check: strength should be meaningful
        # For random noise, strength is typically very low
        has_seasonality = dominant_period is not None and strength > 0.15

        return {
            "dominant_period": dominant_period if has_seasonality else None,
            "strength": strength,
            "seasonality_type": seasonality_type,
            "detected_periods": periods if has_seasonality else [],
            "periods": periods if has_seasonality else [],  # Backward compatibility
            "has_seasonality": has_seasonality,
            "frequency": frequency,
        }

    def _detect_fft(self, data: np.ndarray, max_period: int = 365) -> Dict[str, Any]:
        """Detect seasonality using Fast Fourier Transform."""
        # Detrend data
        detrended = signal.detrend(data)

        # Apply FFT
        fft_vals = np.fft.fft(detrended)
        power = np.abs(fft_vals) ** 2

        # Get frequencies
        frequencies = np.fft.fftfreq(len(data))

        # Only consider positive frequencies
        positive_freq_idx = frequencies > 0
        frequencies = frequencies[positive_freq_idx]
        power = power[positive_freq_idx]

        # Convert frequencies to periods
        periods = 1 / frequencies

        # Filter periods by min/max constraints
        valid_idx = periods >= self.min_period
        valid_idx = valid_idx & (periods <= max_period)

        periods = periods[valid_idx]
        power = power[valid_idx]

        if len(periods) == 0:
            return {"dominant_period": None, "strength": 0.0, "detected_periods": []}

        # Find dominant period
        dominant_idx = np.argmax(power)
        dominant_period = int(round(periods[dominant_idx]))

        # Calculate strength (normalized power)
        strength = float(power[dominant_idx] / np.sum(power))

        # Find all significant periods (power > mean + std)
        threshold = np.mean(power) + np.std(power)
        significant_idx = power > threshold
        detected_periods = [int(round(p)) for p in periods[significant_idx]]
        detected_periods = sorted(list(set(detected_periods)))

        return {
            "dominant_period": dominant_period if strength > 0.1 else None,
            "strength": strength,
            "detected_periods": detected_periods if strength > 0.1 else [],
        }

    def _detect_acf(self, data: np.ndarray, max_period: int = 365) -> Dict[str, Any]:
        """Detect seasonality using Auto-Correlation Function."""
        # Calculate ACF
        max_lag = min(len(data) // 2, max_period)
        acf_values = acf(data, nlags=max_lag, fft=True)

        # Find peaks in ACF
        peaks, properties = signal.find_peaks(acf_values, height=0.1, distance=self.min_period)

        if len(peaks) == 0:
            return {"dominant_period": None, "strength": 0.0, "detected_periods": []}

        # Filter peaks within valid period range
        valid_peaks = peaks[(peaks >= self.min_period) & (peaks <= max_period)]

        if len(valid_peaks) == 0:
            return {"dominant_period": None, "strength": 0.0, "detected_periods": []}

        # Dominant period is first significant peak
        dominant_period = int(valid_peaks[0])

        # Strength is ACF value at dominant period
        strength = float(acf_values[dominant_period])

        # All detected periods
        detected_periods = [int(p) for p in valid_peaks]

        return {
            "dominant_period": dominant_period,
            "strength": strength,
            "detected_periods": detected_periods,
        }

    def _determine_seasonality_type(self, data: np.ndarray, period: Optional[int]) -> str:
        """Determine if seasonality is additive or multiplicative."""
        if period is None or period < 1 or len(data) < 2 * period:
            return "additive"

        # Compare the mean and standard deviation of each complete cycle.
        n_periods = len(data) // period
        cycles = data[: n_periods * period].reshape(n_periods, period)
        levels = np.mean(cycles, axis=1)
        spreads = np.std(cycles, axis=1)

        # Correlation is undefined when either quantity is constant.
        if np.ptp(levels) == 0 or np.ptp(spreads) == 0:
            return "additive"

        correlation = np.corrcoef(levels, spreads)[0, 1]
        return "multiplicative" if correlation > 0.3 else "additive"

    def _no_seasonality_result(self, frequency: Optional[str]) -> Dict[str, Any]:
        """Return result indicating no seasonality detected."""
        return {
            "dominant_period": None,
            "strength": 0.0,
            "seasonality_type": "additive",
            "detected_periods": [],
            "periods": [],  # Backward compatibility
            "has_seasonality": False,
            "frequency": frequency,
        }

    def get_seasonal_periods(self, frequency: str) -> List[int]:
        """Get common seasonal periods for a given frequency.

        Args:
            frequency: Data frequency, as a pandas alias or the result of
                ``pd.infer_freq``: minutes (``'min'``, ``'T'``), hours (``'h'``,
                ``'H'``), days (``'D'``), business days (``'B'``),
                weeks (``'W'``, ``'W-SUN'``), months
                (``'ME'``, ``'MS'``, ``'M'``) or quarters (``'QE-DEC'``,
                ``'QS'``, ``'Q'``). Anchors and multiples are ignored.

        Returns:
            List of common seasonal periods

        Raises:
            ValueError: If ``frequency`` is not a pandas frequency alias, or is
                not one of the kinds above.
        """
        periods_map = {
            "min": [60, 60 * 24, 60 * 24 * 7],  # Minute: hour, day, week
            "h": [24, 24 * 7, 24 * 30],  # Hour: day, week, month
            "D": [7, 30, 365],  # Day: week, month, year
            "B": [5, 21, 252],  # Business day: week, month, year
            "W": [4, 13, 52],  # Week: month, quarter, year
            "M": [3, 6, 12],  # Month: quarter, semi-annual, year
            "Q": [4],  # Quarter: year
        }
        # Aliases that pandas 2.2+ deprecates; map them here so that they keep
        # working without a FutureWarning.
        old_aliases = {"T": "min", "H": "h", "M": "M", "Q": "Q"}

        if frequency in old_aliases:
            return periods_map[old_aliases[frequency]]

        try:
            offset = pd.tseries.frequencies.to_offset(frequency)
        except ValueError as error:
            raise ValueError(f"Unknown frequency {frequency!r}") from error

        # "W-SUN" -> "W", "QE-DEC" -> "QE"; then "ME"/"MS" -> "M", "QE"/"QS" -> "Q".
        kind = offset.rule_code.split("-")[0]
        if kind in ("ME", "MS", "QE", "QS"):
            kind = kind[0]
        if kind not in periods_map:
            raise ValueError(
                f"No seasonal periods for frequency {frequency!r}; expected minutes, "
                "hours, days, business days, weeks, months or quarters"
            )
        return periods_map[kind]
