"""Leakage detection benchmark script."""

from __future__ import annotations

import numpy as np
import pandas as pd

from autoxgb.temporal.leakage_detector import TimeSeriesLeakageDetector


def run_benchmark() -> None:
    rng = np.random.default_rng(42)
    n = 200
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    y = rng.normal(size=n)
    leaky = y + rng.normal(scale=0.05, size=n)
    clean = rng.normal(size=n)

    df = pd.DataFrame({"date": dates, "target": y, "leaky": leaky, "clean": clean})
    detector = TimeSeriesLeakageDetector(df, "target", "date")
    drops = detector.shift_test(["leaky", "clean"])
    print("Leakage benchmark shift test drops:", drops)


if __name__ == "__main__":
    run_benchmark()
