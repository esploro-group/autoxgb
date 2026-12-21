"""Leakage detection benchmark with real leak types and clean autocorrelated controls."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from research.leakage.detector import TimeSeriesLeakageDetector


def generate_benchmark_dataset(
    seed: int = 42, n: int = 300
) -> tuple[pd.DataFrame, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    # Clean autocorrelated target (AR(1) process)
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.7 * y[i - 1] + rng.normal(scale=0.5)

    # Clean control: legitimate past lag feature (yesterday's value)
    lag_clean = pd.Series(y).shift(1).fillna(0).to_numpy()

    # Real leak 1: rolling mean including current y_t (window size 5 including t)
    rolling_mean_leaky = pd.Series(y).rolling(window=5, min_periods=1).mean().to_numpy()

    # Real leak 2: label-derived feature with future shift
    future_leak = pd.Series(y).shift(-1).fillna(0).to_numpy()

    # Real leak 3: restated value (noisy version of future y)
    restated_leak = y + rng.normal(scale=0.01, size=n)

    df = pd.DataFrame(
        {
            "date": dates,
            "target": y,
            "lag_clean": lag_clean,
            "rolling_mean_leaky": rolling_mean_leaky,
            "future_leak": future_leak,
            "restated_leak": restated_leak,
        }
    )

    clean_cols = ["lag_clean"]
    leaky_cols = ["rolling_mean_leaky", "future_leak", "restated_leak"]
    return df, clean_cols, leaky_cols


def run_benchmark(seeds: list[int] = [42, 123, 456]) -> dict[str, Any]:
    results: dict[str, Any] = {
        "leaky_detection_rate": {},
        "clean_false_positive_rate": {},
    }
    leak_types = ["rolling_mean_leaky", "future_leak", "restated_leak"]

    for lt in leak_types:
        detected = 0
        for seed in seeds:
            df, clean, leaky = generate_benchmark_dataset(seed=seed)
            detector = TimeSeriesLeakageDetector(df, "target", "date")
            drops = detector.shift_test([lt] + clean)
            if drops[lt] > 0.15:
                detected += 1
        results["leaky_detection_rate"][lt] = detected / len(seeds)

    fp = 0
    total_clean = 0
    for seed in seeds:
        df, clean, leaky = generate_benchmark_dataset(seed=seed)
        detector = TimeSeriesLeakageDetector(df, "target", "date")
        drops = detector.shift_test(clean)
        for c in clean:
            total_clean += 1
            if drops[c] > 0.15:
                fp += 1
    results["clean_false_positive_rate"]["overall"] = fp / max(1, total_clean)
    return results


if __name__ == "__main__":
    print("Benchmark results:", run_benchmark())
