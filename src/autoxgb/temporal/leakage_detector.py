"""Automated look-ahead leakage detection for time-indexed tabular features."""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Any


class TimeSeriesLeakageDetector:
    """Detects potential look-ahead leakage in time-indexed tabular features."""

    def __init__(self, data: pd.DataFrame, target: str, time_column: str):
        self.data = data.sort_values(by=time_column).reset_index(drop=True)
        self.target = target
        self.time_column = time_column

    def shift_test(self, feature_columns: list[str], lags: int = 1) -> dict[str, float]:
        """Measure relative importance or correlation drop when features are lagged.

        A feature whose predictive power collapses when shifted forward by one step
        may carry same-period or future-dated information.
        """
        results = {}
        y = self.data[self.target]
        for col in feature_columns:
            if col == self.target or col == self.time_column:
                continue
            orig = self.data[col]
            shifted = orig.shift(lags)
            # Compare correlation with target
            valid = ~(orig.isna() | y.isna() | shifted.isna())
            if not valid.any():
                results[col] = 0.0
                continue
            corr_orig = float(np.abs(np.corrcoef(orig[valid], y[valid])[0, 1]))
            corr_shifted = float(np.abs(np.corrcoef(shifted[valid], y[valid])[0, 1]))
            drop = max(0.0, corr_orig - corr_shifted)
            results[col] = drop
        return results
