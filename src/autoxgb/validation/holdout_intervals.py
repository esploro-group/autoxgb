"""Percentile intervals for fixed binary holdout predictions."""

from itertools import groupby

import numpy as np
from sklearn.metrics import roc_auc_score

from autoxgb.validation.evaluator import _binary_inputs, alert_budget_metrics


def bootstrap_holdout_intervals(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    periods: np.ndarray | None = None,
    unavailable_reason: str | None = None,
    n_resamples: int = 499,
    seed: int = 42,
) -> dict:
    """Estimate 90% sampling intervals without fitting or changing a model.

    If supplied, each period is resampled intact. This assumes dependence
    within periods, but independence between them. Otherwise rows are
    resampled within each class, conditioning on observed class counts.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)):
        raise ValueError("n_resamples must be an integer >= 100")
    if n_resamples < 100:
        raise ValueError("At least 100 resamples are required")
    n_resamples = int(n_resamples)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)

    labels, scores = _binary_inputs(labels, scores)
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected holdout probabilities in [0, 1]")
    groups = None
    if periods is not None:
        periods = np.asarray(periods)
        if periods.shape != labels.shape:
            raise ValueError("Expected one period per holdout row")
        if any(p is None or str(p) in {"", "NaT", "nan", "<NA>"} for p in periods):
            raise ValueError("Expected non-missing period identifiers")
        groups = [
            np.fromiter((i for i, _ in group), dtype=np.intp)
            for _, group in groupby(enumerate(periods), key=lambda pair: pair[1])
        ]
        if len({periods[g[0]] for g in groups}) != len(groups):
            raise ValueError("Expected rows from each period to be contiguous")

    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    result: dict = {
        "confidence": 0.9,
        "method": "period-block" if groups is not None else "stratified-row",
        "n_resamples": n_resamples,
        "n_valid": 0,
        "seed": seed,
        "min_per_class": 10,
        "min_periods": 10 if groups is not None else None,
        "periods": len(groups) if groups is not None else None,
        "intervals": {},
        "reason": None,
    }
    if unavailable_reason is not None:
        result["reason"] = unavailable_reason
        return result
    if groups is not None and len(groups) < result["min_periods"]:
        result["reason"] = "Fewer than 10 distinct holdout periods."
        return result
    if min(len(positive), len(negative)) < result["min_per_class"]:
        result["reason"] = "Fewer than 10 holdout rows in at least one class."
        return result

    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {}
    for _ in range(n_resamples):
        if groups is None:
            idx = np.concatenate(
                (rng.choice(positive, len(positive)), rng.choice(negative, len(negative)))
            )
        else:
            idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        y, p = labels[idx], scores[idx]
        if np.all(y == y[0]):
            continue
        metrics = {
            "roc_auc": float(roc_auc_score(y, p)),
            "brier_score": float(np.mean((y - p) ** 2)),
            **alert_budget_metrics(y, p),
        }
        for name, value in metrics.items():
            if not name.startswith("alert_rate_"):
                values.setdefault(name, []).append(value)
        result["n_valid"] += 1

    if 10 * result["n_valid"] < 9 * n_resamples:
        result["reason"] = "Fewer than 90% of resamples contained both classes."
    else:
        result["intervals"] = {
            name: np.percentile(samples, [5, 95]).tolist() for name, samples in values.items()
        }
    return result
