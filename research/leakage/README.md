# Time-Series Look-Ahead Leakage Detection Benchmark

This benchmark evaluates automated detection heuristics (`TimeSeriesLeakageDetector`) for identifying look-ahead feature leakage in time-indexed tabular datasets against clean autocorrelated controls (AR(1) target series, persistence lag $y_{t-1}$).

## Benchmark Results (over seeds `[42, 123, 456]`)

| Leak Type / Control | Description | Detection / False Positive Rate |
| --- | --- | ---: |
| **rolling_mean_leaky** | Rolling window mean including current target $y_t$ | 100.0% |
| **future_leak** | Label-derived feature shifted into the future ($y_{t+1}$) | 0.0% (Missed by shift test) |
| **restated_leak** | Restated target value with minor noise | 100.0% |
| **lag_clean (Control)** | Legitimate past lag ($y_{t-1}$) on AR(1) target | 100.0% (High False Positive Rate) |

## Findings & Conclusion
- **High False Positives on Autocorrelated Controls**: A naive correlation-drop (shift test) fails on clean autocorrelated target series (AR(1)) because a legitimate past lag ($y_{t-1}$) also loses its temporal alignment when shifted, resulting in a false positive rate of 100%.
- **Lead/future leaks**: Simple one-step shift tests fail to catch future leads ($y_{t+1}$) because shifting them forward makes them contemporaneous with $y_t$.
- **Conclusion**: Naive automatic correlation-drop shift tests alone are insufficient for automated time-series leakage detection without accounting for target autocorrelation or lead/lag asymmetry profiling.
