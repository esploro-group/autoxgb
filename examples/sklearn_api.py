"""Run a chronological scikit-learn classification example entirely offline."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from autoxgb.sklearn import AutoXGBClassifier


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a row-local feature and preserve timestamps for the estimator."""
    return frame.assign(signal_magnitude=frame["signal"].abs())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--workdir", type=Path, default=None, help="default: a temp dir")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    n_rows = 360
    labels = np.arange(n_rows) % 2
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=n_rows, freq="h"),
            "signal": (2 * labels - 1) + rng.normal(scale=0.9, size=n_rows),
            "noise": rng.normal(size=n_rows),
        }
    )
    X, X_later = frame.iloc[:-12], frame.iloc[-12:]
    y = labels[:-12]
    pipeline = make_pipeline(
        FunctionTransformer(add_features),
        AutoXGBClassifier(
            n_trials=args.n_trials, metric="roc_auc", time_column="timestamp", n_splits=3
        ),
    )

    # KFold can train on rows later than its validation window. TimeSeriesSplit
    # trains on a growing prefix; time_column also orders the estimator's internal validation.
    scores = cross_val_score(
        pipeline, X, y, cv=TimeSeriesSplit(n_splits=3), scoring="roc_auc", error_score="raise"
    )
    pipeline.fit(X, y)
    probabilities = pipeline.predict_proba(X_later)

    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="autoxgb-sklearn-"))
    workdir.mkdir(parents=True, exist_ok=True)
    output = workdir / "sklearn-results.json"
    output.write_text(
        json.dumps(
            {
                "cv_roc_auc": scores.tolist(),
                "classes": pipeline.classes_.tolist(),
                "last_training_timestamp": X["timestamp"].iloc[-1].isoformat(),
                "prediction_timestamps": [value.isoformat() for value in X_later["timestamp"]],
                "predict_proba": probabilities.tolist(),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"TimeSeriesSplit ROC AUC: {scores.round(3).tolist()}")
    print(f"Predicted probabilities for {len(X_later)} later rows: {output}")


if __name__ == "__main__":
    main()
