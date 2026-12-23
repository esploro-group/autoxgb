# Time-Series Look-Ahead Leakage Detection Benchmark

This benchmark evaluates automated detection heuristics (`TimeSeriesLeakageDetector`) for identifying look-ahead feature leakage in time-indexed tabular datasets across two benchmark suites: AR(1) target series and Trading Forward-Return labels.

## Benchmark Suite 1: AR(1) Target Series Benchmark (over seeds `[42, 123, 456]`)

| Leak Type / Control | Description | Detection / False Positive Rate |
| --- | --- | ---: |
| **rolling_mean_leaky** | Rolling window mean including current target $y_t$ | 100.0% |
| **restated_leak** | Restated target value with minor noise | 100.0% |
| **lag_clean (Control)** | Legitimate past lag ($y_{t-1}$) on AR(1) target | 100.0% (High FP rate for naive shift test) |

## Benchmark Suite 2: Trading Forward-Return Benchmark ($y_t = (P_{t+h} - P_t) / P_t$, over seeds `[42, 123, 456]`)

| Leak Type / Control | Description | Detection / False Positive Rate |
| --- | --- | ---: |
| **right_aligned_return** | Feature computed over $(t, t+h)$ using future prices | 100.0% |
| **historical_return (Control)** | Legitimate historical return over $(t-h, t)$ | 0.0% (FP rate) |
| **overlapping_clean (Control)** | Adjacent rows sharing overlapping label windows ($h > 1$) | 0.0% (FP rate) |

## Findings & Conclusion
- **Forward-Return Leaks**: Shift tests successfully detect right-aligned future-peeking price features (window inside $(t, t+h)$) against forward-return labels.
- **Autocorrelated Controls**: Naive shift tests exhibit high false-positive rates on clean AR(1) lag controls, indicating that correlation-drop tests require temporal awareness or lead/lag asymmetry profiling to avoid false alarms.
- **Overlapping Labels**: Unpurged split overlaps with $h > 1$ are recognized as split-level rather than feature-level leakage.
