"""Selection diagnostics for walk-forward tuning scores."""

from itertools import combinations
from typing import Any

import numpy as np


def backtest_overfitting(trial_scores: list[dict[str, Any]]) -> dict[str, int | float | None]:
    """Estimate PBO by combinatorially symmetric cross-validation (CSCV).

    Rows come from validation_summary()["trial_scores"]. Scores are the
    objectives Optuna maximises, including negated errors. Rank only trials
    scored on every fold, so all candidates face exactly the same windows.
    """
    complete = [
        row["scores"]
        for row in trial_scores
        if row["state"] == "complete"
        and all(s is not None and np.isfinite(s) for s in row["scores"])
    ]
    result: dict[str, int | float | None] = {
        "complete_trials": len(complete),
        "excluded_trials": len(trial_scores) - len(complete),
        "probability": None,
    }
    if len(complete) < 10 or len(complete[0]) < 6:
        return result

    scores = np.asarray(complete, dtype=float)
    # CSCV needs an even block count. Keep every fold, grouping adjacent
    # folds where necessary. At most C(12, 6) = 924 splits, with no refits.
    n_folds = scores.shape[1]
    n_blocks = min(12, n_folds - n_folds % 2)
    blocks = np.stack([part.mean(axis=1) for part in np.array_split(scores, n_blocks, axis=1)])
    result["blocks"] = n_blocks

    losses = []
    for selected in combinations(range(n_blocks), n_blocks // 2):
        mask = np.zeros(n_blocks, dtype=bool)
        mask[list(selected)] = True
        selection = blocks[mask].mean(axis=0)
        complement = blocks[~mask].mean(axis=0)
        median = np.median(complement)
        # Average across tied winners rather than favouring the first trial.
        winners = complement[selection == selection.max()]
        losses.append(np.mean((winners < median) + 0.5 * (winners == median)))

    result["probability"] = float(np.mean(losses))
    return result
