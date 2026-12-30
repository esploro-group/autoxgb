"""Unit tests for TimeSeriesLeakageDetector."""

from __future__ import annotations

from research.leakage.benchmark import (
    generate_ar1_benchmark_dataset,
    generate_trading_benchmark_dataset,
    run_benchmark,
)
from research.leakage.detector import TimeSeriesLeakageDetector


def test_leakage_detector_ar1_dataset():
    df, clean, leaky = generate_ar1_benchmark_dataset(seed=42)
    detector = TimeSeriesLeakageDetector(df, "target", "date")
    features = leaky + clean
    drops = detector.shift_test(features)
    for lt in leaky:
        assert isinstance(drops[lt], float)


def test_leakage_detector_trading_dataset():
    df, clean, leaky = generate_trading_benchmark_dataset(seed=42)
    detector = TimeSeriesLeakageDetector(df, "target", "date")
    features = leaky + clean
    drops = detector.shift_test(features)
    for lt in leaky:
        assert isinstance(drops[lt], float)


def test_run_benchmark():
    results = run_benchmark(seeds=[42])
    assert "leaky_detection_rate" in results
    assert "clean_false_positive_rate" in results
