"""HyperparameterOptimizer validates n_trials when it is created."""

import numpy as np
import pytest

from autoxgb.training import HyperparameterOptimizer


@pytest.mark.parametrize("n_trials", [0, -3, 2.5, "5", True, None])
def test_rejects_n_trials_that_is_not_a_positive_integer(n_trials):
    with pytest.raises(ValueError, match="n_trials"):
        HyperparameterOptimizer(n_trials=n_trials, show_progress_bar=False)


def test_accepts_numpy_integer_and_runs_exact_trials():
    calls = 0

    def objective(trial):
        nonlocal calls
        calls += 1
        return trial.suggest_float("x", 0, 1)

    optimizer = HyperparameterOptimizer(n_trials=np.int64(2), show_progress_bar=False)
    params = optimizer.optimize(objective)

    assert "x" in params
    assert calls == 2
    assert len(optimizer.study.trials) == 2
