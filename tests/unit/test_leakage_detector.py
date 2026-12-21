"""Unit tests for TimeSeriesLeakageDetector."""

import numpy as np
import pandas as pd
from autoxgb.temporal.leakage_detector import TimeSeriesLeakageDetector


def test_shift_test_detects_leaky_features():
    rng = np.random.default_rng(42)
    n = 100
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    y = rng.normal(size=n)
    # Leaky feature includes current y
    leaky = y + rng.normal(scale=0.1, size=n)
    # Clean feature is independent lagged noise
    clean = rng.normal(size=n)

    df = pd.DataFrame({"date": dates, "target": y, "leaky": leaky, "clean": clean})
    detector = TimeSeriesLeakageDetector(df, "target", "date")
    drops = detector.shift_test(["leaky", "clean"])

    assert drops["leaky"] > drops["clean"]
