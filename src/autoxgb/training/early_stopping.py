"""Select tree counts strictly inside walk-forward training windows."""

from typing import Any

import numpy as np
import pandas as pd

from autoxgb.preprocessing.encoder import AutoEncoder
from autoxgb.validation.splitter import (
    duration_train_end,
    exclude_test_entities,
    parse_gap,
    period_offsets,
)


def stopping_split(
    X: pd.DataFrame,
    y: pd.Series,
    times: pd.Series,
    entities: pd.Series | None,
    *,
    task: str,
    split_by: str,
    gap: int | str,
    info: dict[str, Any],
) -> tuple | None:
    """Encode an inner split once per fold, before any trials run."""
    offsets = period_offsets(times.to_numpy()) if split_by == "period" else None
    units = len(X) if offsets is None else len(offsets) - 1
    count, duration = parse_gap(gap)
    start = units - round(units * 0.2)
    end = start - count
    if units < 5 or end < 1:
        info["early_stopping_fallback"] = "too short for a validation slice and gap"
        return None
    if offsets is not None:
        start, end = int(offsets[start]), int(offsets[end])
    if duration is not None:
        try:
            end = duration_train_end(pd.DatetimeIndex(times), start, duration, "early stopping")
        except ValueError:
            info["early_stopping_fallback"] = "no training rows before the duration gap"
            return None
    if times.iloc[end - 1] == times.iloc[start]:
        info["early_stopping_fallback"] = "timestamp spans the inner split"
        return None

    train, valid = np.arange(end), np.arange(start, len(X))
    if entities is not None:
        try:
            train, _ = exclude_test_entities(entities, train, valid, "early stopping")
        except ValueError:
            info["early_stopping_fallback"] = "no training rows after entity exclusion"
            return None

    y_train, y_valid = y.iloc[train], y.iloc[valid]
    if task == "classification" and (y_train.nunique() < y.nunique() or y_valid.nunique() < 2):
        info["early_stopping_fallback"] = "missing class in inner split"
        return None
    encoder = AutoEncoder()
    X_train = encoder.fit_transform(X.iloc[train], y_train)
    return X_train, y_train, encoder.transform(X.iloc[valid]), y_valid


def record_tree_counts(
    info: dict[str, Any], iterations: list[int | None], cap: int, patience: int
) -> int:
    """Use the winning trial's one-based counts, ignoring fallback folds."""
    counts = []
    for fold, iteration in zip(info["folds"], iterations, strict=True):
        fold["best_iteration"] = iteration
        fold["n_estimators"] = cap if iteration is None else iteration + 1
        if iteration is not None:
            counts.append(iteration + 1)
    chosen = int(np.median(counts) + 0.5) if counts else cap
    info["early_stopping"] = {"rounds": patience, "cap": cap, "n_estimators": chosen}
    return chosen
