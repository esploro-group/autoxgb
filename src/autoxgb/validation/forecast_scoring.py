"""Score externally supplied probabilities on labelled binary events."""

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import norm

from .comparison import _bootstrap_counts


def _inputs(y_true: ArrayLike, p: ArrayLike, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must be between 0 and 0.5")
    y, prob = np.asarray(y_true, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or not y.size or prob.shape != y.shape:
        raise ValueError("expected nonempty vectors of the same length")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("outcomes must be binary")
    if not ((prob >= 0) & (prob <= 1)).all():
        raise ValueError("probabilities must be finite and in [0, 1]")
    return y, prob


def _log_losses(y: np.ndarray, p: np.ndarray, epsilon: float) -> np.ndarray:
    # Clip the probability of the observed outcome directly to avoid log(1 - 1).
    return -np.log(np.clip(np.where(y == 1, p, 1 - p), epsilon, 1 - epsilon))


def _wilson(rate: float, n: int) -> list[float]:
    z = float(norm.ppf(0.975))
    center = rate + z**2 / (2 * n)
    radius = z * np.sqrt((rate * (1 - rate) + z**2 / (4 * n)) / n)
    scale = 1 + z**2 / n
    return [max(0.0, (center - radius) / scale), min(1.0, (center + radius) / scale)]


def score_forecasts(
    y_true: ArrayLike,
    p: ArrayLike,
    *,
    bins: int = 10,
    groups: ArrayLike | None = None,
    epsilon: float = 1e-15,
) -> dict[str, Any]:
    """Score binary forecasts. Only log loss clips probabilities (default epsilon 1e-15).

    n_clipped counts affected forecasts. Nonempty equal-width bins include Wilson
    95% intervals for the observed rate. The Murphy terms reconstruct the Brier
    score exactly when each bin contains a single distinct forecast probability.
    """
    y, prob = _inputs(y_true, p, epsilon)
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("bins must be a positive integer")
    indices = np.minimum((prob * bins).astype(int), bins - 1)
    base = float(y.mean())
    reliability = resolution = 0.0
    table = []
    for index in np.unique(indices):
        mask = indices == index
        count = int(mask.sum())
        forecast, rate = float(prob[mask].mean()), float(y[mask].mean())
        reliability += count / y.size * (forecast - rate) ** 2
        resolution += count / y.size * (rate - base) ** 2
        table.append(
            dict(
                bin=int(index),
                count=count,
                mean_forecast=forecast,
                observed_rate=rate,
                interval=_wilson(rate, count),
            )
        )
    result: dict[str, Any] = dict(
        brier=float(np.mean((prob - y) ** 2)),
        log_loss=float(_log_losses(y, prob, epsilon).mean()),
        n_clipped=int(np.count_nonzero((prob < epsilon) | (prob > 1 - epsilon))),
        reliability=reliability,
        resolution=resolution,
        uncertainty=base * (1 - base),
        bins=table,
    )
    if groups is not None:
        labels = np.asarray(groups, dtype=object)
        if labels.shape != y.shape or pd.isna(labels).any():
            raise ValueError("provide one nonmissing group per forecast")
        result["groups"] = {
            key: score_forecasts(y[labels == key], prob[labels == key], bins=bins, epsilon=epsilon)
            for key in pd.unique(labels)
        }
    return result


def compare_forecasts(
    y_true: ArrayLike, p_a: ArrayLike, p_b: ArrayLike, *, epsilon: float = 1e-15
) -> dict[str, Any]:
    """Return B minus A losses and paired 95% bootstrap intervals for independent events."""
    y, a = _inputs(y_true, p_a, epsilon)
    _, b = _inputs(y, p_b, epsilon)
    delta = np.column_stack(
        (
            (b - y) ** 2 - (a - y) ** 2,
            _log_losses(y, b, epsilon) - _log_losses(y, a, epsilon),
        )
    )
    draws = [counts @ delta / y.size for counts in _bootstrap_counts(y.size, block=1)]
    result = {}
    for i, metric in enumerate(("brier", "log_loss")):
        result[metric] = float(delta[:, i].mean())
        result[metric + "_ci95"] = np.quantile(np.asarray(draws)[:, i], [0.025, 0.975]).tolist()
    return result
