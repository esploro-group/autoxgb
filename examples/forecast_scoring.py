"""Compare two forecasts for the same 2,000 synthetic binary events."""

import numpy as np

from autoxgb.validation.forecast_scoring import compare_forecasts, score_forecasts


def main() -> None:
    rng = np.random.default_rng(42)
    calibrated = rng.uniform(0.05, 0.95, 2000)
    outcomes = rng.binomial(1, calibrated)
    overconfident = calibrated**2 / (calibrated**2 + (1 - calibrated) ** 2)
    for label, forecasts in [("calibrated", calibrated), ("overconfident", overconfident)]:
        scores = score_forecasts(outcomes, forecasts)
        print(label, scores["brier"], scores["log_loss"], scores["n_clipped"])
    print("Overconfident minus calibrated:", compare_forecasts(outcomes, calibrated, overconfident))


if __name__ == "__main__":
    main()
