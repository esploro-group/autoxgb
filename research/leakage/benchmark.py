"""Leakage detection benchmark with AR(1) controls and trading forward-return labels."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from research.leakage.detector import TimeSeriesLeakageDetector


def generate_ar1_benchmark_dataset(
    seed: int = 42, n: int = 300
) -> tuple[pd.DataFrame, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    # Autocorrelated AR(1) target series
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.7 * y[i - 1] + rng.normal(scale=0.5)

    lag_clean = pd.Series(y).shift(1).fillna(0).to_numpy()
    rolling_mean_leaky = pd.Series(y).rolling(window=5, min_periods=1).mean().to_numpy()
    restated_leak = y + rng.normal(scale=0.01, size=n)

    df = pd.DataFrame(
        {
            "date": dates,
            "target": y,
            "lag_clean": lag_clean,
            "rolling_mean_leaky": rolling_mean_leaky,
            "restated_leak": restated_leak,
        }
    )
    return df, ["lag_clean"], ["rolling_mean_leaky", "restated_leak"]


def generate_trading_benchmark_dataset(
    seed: int = 42, n: int = 300, horizon: int = 5
) -> tuple[pd.DataFrame, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")

    prices = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, size=n)))

    # Forward return label: return over (t, t+h)
    target = np.zeros(n)
    for i in range(n - horizon):
        target[i] = (prices[i + horizon] - prices[i]) / prices[i]
    target[n - horizon :] = target[n - horizon - 1]

    # Real leak: feature with partial look-ahead (k = horizon // 2)
    k = max(1, horizon // 2)
    right_aligned_return = np.zeros(n)
    for i in range(n - k):
        right_aligned_return[i] = (prices[i + k] - prices[i]) / prices[i]
    right_aligned_return[n - k :] = right_aligned_return[n - k - 1]

    # Clean historical return over (t-h, t)
    historical_return = np.zeros(n)
    for i in range(horizon, n):
        historical_return[i] = (prices[i] - prices[i - horizon]) / prices[i - horizon]
    historical_return = pd.Series(historical_return).shift(horizon).fillna(0).to_numpy()

    # Overlapping label control (h > 1 sharing label window, clean feature)
    overlapping_clean = pd.Series(prices).pct_change(periods=1).fillna(0).to_numpy()

    df = pd.DataFrame(
        {
            "date": dates,
            "target": target,
            "historical_return": historical_return,
            "overlapping_clean": overlapping_clean,
            "right_aligned_return": right_aligned_return,
        }
    )
    return df, ["historical_return", "overlapping_clean"], ["right_aligned_return"]


def run_benchmark(seeds: list[int] | None = None) -> dict[str, Any]:
    if seeds is None:
        seeds = [42, 123, 456]
    results: dict[str, Any] = {
        "leaky_detection_rate": {},
        "clean_false_positive_rate": {},
    }
    leak_types = ["right_aligned_return"]

    for lt in leak_types:
        detected = 0
        for seed in seeds:
            df, clean, leaky = generate_trading_benchmark_dataset(seed=seed)
            detector = TimeSeriesLeakageDetector(df, "target", "date")
            drops = detector.shift_test([lt] + clean)
            if drops[lt] > 0.15:
                detected += 1
        results["leaky_detection_rate"][lt] = detected / len(seeds)

    fp = 0
    total_clean = 0
    for seed in seeds:
        df, clean, leaky = generate_trading_benchmark_dataset(seed=seed)
        detector = TimeSeriesLeakageDetector(df, "target", "date")
        drops = detector.shift_test(clean)
        for c in clean:
            total_clean += 1
            if drops[c] > 0.15:
                fp += 1
    results["clean_false_positive_rate"]["overall"] = fp / max(1, total_clean)
    return results


if __name__ == "__main__":
    print("Running benchmarks...")
    print(run_benchmark())
