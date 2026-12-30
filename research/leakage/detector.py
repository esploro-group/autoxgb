"""Automated look-ahead leakage detection research prototype."""

from __future__ import annotations

__all__ = ["TimeSeriesLeakageDetector"]

import numpy as np
import pandas as pd


class TimeSeriesLeakageDetector:
    """Detects potential look-ahead leakage in time-indexed tabular features."""

    def __init__(self, data: pd.DataFrame, target: str, time_column: str):
        self.data = data.sort_values(by=time_column).reset_index(drop=True)
        self.target = target
        self.time_column = time_column

    def shift_test(self, feature_columns: list[str], lags: int = 1) -> dict[str, float]:
        """Measure correlation drop when features are lagged by one or more periods."""
        results = {}
        y = self.data[self.target]
        for col in feature_columns:
            if col == self.target or col == self.time_column:
                continue
            orig = self.data[col]
            shifted = orig.shift(lags)
            valid = ~(orig.isna() | y.isna() | shifted.isna())
            if not valid.any():
                results[col] = 0.0
                continue
            corr_orig = float(np.abs(np.corrcoef(orig[valid], y[valid])[0, 1]))
            corr_shifted = float(np.abs(np.corrcoef(shifted[valid], y[valid])[0, 1]))
            drop = max(0.0, corr_orig - corr_shifted)
            results[col] = drop
        return results

    def lead_lag_asymmetry(self, feature_columns: list[str]) -> dict[str, dict[str, float]]:
        """Compare feature correlation against y_{t-1}, y_t, and y_{t+1}."""
        results = {}
        y = self.data[self.target]
        y_lead = y.shift(-1)
        y_lag = y.shift(1)
        for col in feature_columns:
            if col == self.target or col == self.time_column:
                continue
            feat = self.data[col]
            valid = ~(feat.isna() | y.isna() | y_lead.isna() | y_lag.isna())
            if not valid.any():
                results[col] = {"corr_lag": 0.0, "corr_contemp": 0.0, "corr_lead": 0.0}
                continue
            corr_lag = float(np.abs(np.corrcoef(feat[valid], y_lag[valid])[0, 1]))
            corr_contemp = float(np.abs(np.corrcoef(feat[valid], y[valid])[0, 1]))
            corr_lead = float(np.abs(np.corrcoef(feat[valid], y_lead[valid])[0, 1]))
            results[col] = {
                "corr_lag": corr_lag,
                "corr_contemp": corr_contemp,
                "corr_lead": corr_lead,
            }
        return results
