"""Paired comparisons of saved binary classifiers on a single labelled holdout."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from autoxgb.training.trainer import AutoXGBTrainer
from autoxgb.validation.evaluator import alert_budget_metrics


@dataclass
class Classifier:
    trainer: AutoXGBTrainer
    # Workspace models may need their original template and input column selection.
    prepare: Callable[[pd.DataFrame], pd.DataFrame] | None = None

    def features(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.prepare(frame) if self.prepare else frame


def _labels(frame: pd.DataFrame, target: str, classes: np.ndarray) -> np.ndarray:
    if target not in frame or not frame[target].isin(classes).all():
        raise ValueError(
            f"Expected a non-missing {target!r} from the model's two classes on every row"
        )
    y = (frame[target] == classes[1]).to_numpy(dtype=int)
    if np.unique(y).size != 2:
        raise ValueError("Both classes must occur in the labelled data")
    return y


def _times(frame: pd.DataFrame, column: str, numeric: bool) -> np.ndarray:
    if column not in frame or frame[column].isna().any():
        raise ValueError(f"Missing comparison times in {column!r}")
    values = frame[column]
    if numeric:
        if pd.api.types.is_datetime64_any_dtype(values):
            raise ValueError("Expected numeric times")
        times = pd.to_numeric(values, errors="raise").to_numpy()
    else:
        if pd.api.types.is_numeric_dtype(values):
            raise ValueError("Expected dates, not numeric timestamps")
        try:
            parsed = pd.to_datetime(values, utc=True, errors="raise")
        except ValueError as original_error:
            try:
                parsed = pd.to_datetime(values, format="ISO8601", utc=True, errors="raise")
            except ValueError:
                raise original_error from None
        times = parsed.to_numpy(dtype="datetime64[ns]")
    if not np.isfinite(times).all():
        raise ValueError("Expected finite comparison times")
    return times


def _periods(
    models: tuple[Classifier, Classifier], frame: pd.DataFrame, column: str | None
) -> np.ndarray | None:
    """Require matching fits and a strictly later holdout before scoring either model."""
    a, b = (model.trainer for model in models)
    column = column or a.time_column or b.time_column
    if column is None:
        return None

    def bounds(trainer: AutoXGBTrainer) -> np.ndarray:
        period = (trainer.manifest or {}).get("time_range")
        if trainer.time_column != column or not period or len(period) != 2:
            raise ValueError(f"Both models need a recorded training window for {column!r}")
        return _times(pd.DataFrame({column: period}), column, isinstance(period[0], (int, float)))

    first, second = bounds(a), bounds(b)
    if (
        (first.dtype.kind == "M") != (second.dtype.kind == "M")
        or not np.array_equal(first, second)
        or first[0] > first[1]
    ):
        raise ValueError("Champion and challenger training windows must match")
    times = _times(frame, column, first.dtype.kind != "M")
    if times.min() <= first[1]:
        raise ValueError("Comparison rows must follow both training windows without overlap")
    return times


def _placements(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fraction of b below each score in a, counting ties as half."""
    ordered = np.sort(b)
    return (np.searchsorted(ordered, a, "left") + np.searchsorted(ordered, a, "right")) / (
        2 * len(b)
    )


def _bootstrap_counts(n: int, block: int) -> Iterator[np.ndarray]:
    """Draw shared row multiplicities for paired circular block resampling."""
    rng = np.random.default_rng(115)
    for _ in range(1000):
        starts = rng.integers(n, size=(n + block - 1) // block)
        sample = (starts[:, None] + np.arange(block)).ravel()[:n] % n
        yield np.bincount(sample, minlength=n)


def _paired_intervals(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, times: np.ndarray | None
) -> dict[str, Any]:
    # All differences are challenger minus champion. Never resample the two separately.
    losses = (b - y) ** 2 - (a - y) ** 2
    auc = float(roc_auc_score(y, b) - roc_auc_score(y, a))
    brier = float(losses.mean())
    result: dict[str, Any] = {"auc": auc, "brier": brier}
    if times is None:
        pos, neg = y == 1, y == 0
        # Paired DeLong variance: subtract placements before computing variance.
        v = _placements(b[pos], b[neg]) - _placements(a[pos], a[neg])
        w = _placements(a[neg], a[pos]) - _placements(b[neg], b[pos])

        def interval(delta: float, *parts: np.ndarray) -> list[float] | None:
            if any(len(part) < 2 for part in parts):
                return None
            se = np.sqrt(sum(part.var(ddof=1) / len(part) for part in parts))
            return [float(delta - norm.ppf(0.975) * se), float(delta + norm.ppf(0.975) * se)]

        return dict(
            result,
            method="paired DeLong / paired mean",
            auc_ci95=interval(auc, v, w),
            brier_ci95=interval(brier, losses),
        )

    # Circular moving blocks of consecutive distinct times. Rows at the same time
    # always travel together. Precompute ranks once for weighted resamples.
    periods, group = np.unique(times, return_inverse=True)
    n = len(periods)
    if n < 2:
        raise ValueError("A block comparison needs at least two distinct holdout times")
    block = round(n ** (1 / 3))
    ranks = [np.unique(scores, return_inverse=True)[1] for scores in (a, b)]

    def weighted_auc(rank: np.ndarray, weights: np.ndarray) -> float:
        # A positive wins against all lower negatives and half the tied ones.
        positives = np.bincount(rank, weights=weights * y)
        negatives = np.bincount(rank, weights=weights * (1 - y))
        wins = positives @ (negatives.cumsum() - negatives / 2)
        return float(wins / (positives.sum() * negatives.sum()))

    auc_draws, brier_draws = [], []
    for counts in _bootstrap_counts(n, block):
        weights = counts[group]
        brier_draws.append(np.average(losses, weights=weights))
        if 0 < weights @ y < weights.sum():
            auc_draws.append(weighted_auc(ranks[1], weights) - weighted_auc(ranks[0], weights))
    return dict(
        result,
        method="paired circular block bootstrap",
        block_periods=block,
        draws=len(brier_draws),
        valid_auc_draws=len(auc_draws),
        auc_ci95=np.quantile(auc_draws, [0.025, 0.975]).tolist() if len(auc_draws) >= 2 else None,
        brier_ci95=np.quantile(brier_draws, [0.025, 0.975]).tolist(),
    )


def _metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    alerts = alert_budget_metrics(y, scores)
    return {
        "auc": float(roc_auc_score(y, scores)),
        "brier": float(np.mean((scores - y) ** 2)),
        "budgets": {
            f"{pct}%": {
                "flagged": round(len(y) * alerts[f"alert_rate_at_{pct}pct"]),
                "realised_rate": alerts[f"alert_rate_at_{pct}pct"],
                "precision": alerts[f"precision_at_{pct}pct"],
                "recall": alerts[f"recall_at_{pct}pct"],
            }
            for pct in (1, 2, 5)
        },
    }


def _common_counts(
    y: np.ndarray, scores: dict[str, np.ndarray], models: dict[str, Any]
) -> dict[str, Any]:
    """At unequal realised budgets, compare exactly k rows as a second view."""
    common: dict[str, Any] = {}
    # Include every tie in the primary report. Only this sensitivity check breaks
    # boundary ties, using the same input row order for all models, never labels.
    ranks = {}
    for budget in models["Champion"]["budgets"]:
        counts = [m["budgets"][budget]["flagged"] for m in models.values()]
        if len(set(counts)) == 1:
            continue
        k = min(models[name]["budgets"][budget]["flagged"] for name in ("Champion", "Challenger"))
        common[budget] = {}
        for name, p in scores.items():
            if name not in ranks:
                ranks[name] = np.argsort(-p, kind="stable")
            hits = int(y[ranks[name][:k]].sum())
            common[budget][name] = {
                "flagged": k,
                "realised_rate": k / len(y),
                "precision": hits / k,
                "recall": hits / int(y.sum()),
            }
    return common


def _markdown(report: dict[str, Any]) -> str:
    models = report["models"]
    lines = [
        "## Model comparison",
        "",
        f"All {report['rows']} rows used ({report['positives']} positives).",
        "",
        "Alert rows show count / realised rate / precision / recall.",
        "",
        "| Metric | " + " | ".join(models) + " |",
        "| --- |" + " ---: |" * len(models),
    ]
    for key, label in [("auc", "ROC AUC"), ("brier", "Brier score")]:
        lines.append(f"| {label} | " + " | ".join(f"{m[key]:.6f}" for m in models.values()) + " |")

    def add_budget(label: str, values: list[dict[str, Any]]) -> None:
        cells = [
            f"{t['flagged']} / {t['realised_rate']:.2%} / {t['precision']:.4f} / {t['recall']:.4f}"
            for t in values
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    for budget in ("1%", "2%", "5%"):
        add_budget(f"{budget} target", [m["budgets"][budget] for m in models.values()])
        if budget in report["common_counts"]:
            add_budget(f"{budget} common count", list(report["common_counts"][budget].values()))
    if report["common_counts"]:
        lines.extend(["", "Only the common-count rows break ties, in input order."])
    diff = report["difference"]
    lines.extend(["", f"Challenger minus champion ({diff['method']}, 95% intervals)", ""])
    for key, label in [("auc", "ROC AUC"), ("brier", "Brier score")]:
        ci = diff[key + "_ci95"]
        bounds = f"[{ci[0]:.6f}, {ci[1]:.6f}]" if ci is not None else "interval unavailable"
        lines.append(f"- {label} {diff[key]:+.6f} {bounds}")
    lines.extend(["", report["window_check"]])
    return "\n".join(lines) + "\n"


def compare_models(
    champion: Classifier,
    challenger: Classifier,
    data: pd.DataFrame,
    *,
    target: str,
    time_column: str | None = None,
    benchmark_train: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate the two saved classifiers on exactly the supplied rows."""
    models = champion, challenger
    classes = champion.trainer.classes_
    if (
        classes is None
        or len(classes) != 2
        or any(m.trainer.task != "classification" for m in models)
        or challenger.trainer.classes_ is None
        or not np.array_equal(classes, challenger.trainer.classes_)
    ):
        raise ValueError("Expected binary classifiers with the same class labels")
    y = _labels(data, target, classes)
    times = _periods(models, data, time_column)
    features = data.drop(columns=[target])
    scores = {
        name: m.trainer.predict_proba(m.features(features))[:, 1].astype(float)
        for name, m in zip(("Champion", "Challenger"), models)
    }
    if benchmark_train is not None:
        column = time_column or champion.trainer.time_column
        if times is None or not column:
            raise ValueError("The logistic benchmark needs a separate, earlier dated training set")
        labels = _labels(benchmark_train, target, classes)
        earlier = _times(benchmark_train, column, times.dtype.kind != "M")
        if not (earlier.max() < times.min()):
            raise ValueError("Benchmark training must finish before the comparison rows")

        # Reuse the frozen champion encoder. Fit only the logistic coefficients.
        def encode(frame: pd.DataFrame) -> pd.DataFrame:
            return champion.trainer._encode(champion.features(frame))

        baseline = LogisticRegression(max_iter=1000).fit(
            encode(benchmark_train.drop(columns=[target])), labels
        )
        scores["Logistic"] = baseline.predict_proba(encode(features))[:, 1]

    window_check = "No recorded time axis. Training overlap could not be checked."
    if times is not None:
        boundaries = np.array([times.min(), times.max()])
        if times.dtype.kind == "M":
            boundaries = np.datetime_as_string(boundaries, unit="auto")
        window_check = f"Training windows match. Holdout from {boundaries[0]} to {boundaries[1]} follows both fits."

    metrics = {name: _metrics(y, p) for name, p in scores.items()}
    report = {
        "rows": len(y),
        "positives": int(y.sum()),
        "positive_class": str(classes[1]),
        "models": metrics,
        "common_counts": _common_counts(y, scores, metrics),
        "difference": _paired_intervals(y, scores["Champion"], scores["Challenger"], times),
        "window_check": window_check,
    }
    return {**report, "markdown": _markdown(report)}
