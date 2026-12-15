"""Combinatorially symmetric cross-validation of recorded tuning scores."""

import numpy as np
import pytest

from autoxgb.reporting.model_card import ModelCardGenerator
from autoxgb.validation.overfitting import backtest_overfitting


def rows(matrix):
    return [
        {"trial_id": i, "state": "complete", "scores": scores}
        for i, scores in enumerate(matrix.tolist())
    ]


def card(pbo):
    generator = ModelCardGenerator(model_name="test")
    info = {"tuning_metric": "roc_auc", "tuning_mean": 0.75, "pbo": pbo}
    generator.add_training_details(n_samples=100, validation_info=info)
    return generator.generate()


def test_noise_is_at_chance_across_independent_searches():
    rng = np.random.default_rng(0)
    estimates = [
        backtest_overfitting(rows(rng.normal(size=(40, 8))))["probability"] for _ in range(40)
    ]
    assert np.mean(estimates) == pytest.approx(0.5, abs=0.05)


def test_dominant_trial_and_exclusions_at_reporting_threshold():
    matrix = rows(np.zeros((10, 6)))
    matrix[0]["scores"] = [1.0] * 6
    matrix.extend(
        [
            {"trial_id": 10, "state": "pruned", "scores": [3.0] * 3 + [None] * 3},
            {"trial_id": 11, "state": "complete", "scores": [None] + [2.0] * 5},
        ]
    )
    summary = backtest_overfitting(matrix)
    assert summary == {"probability": 0.0, "blocks": 6, "complete_trials": 10, "excluded_trials": 2}
    text = card(summary)
    assert "Tuning mean (roc_auc):** 0.7500" in text
    assert "Probability of backtest overfitting (PBO):** 0.0%" in text
    assert "10 complete trials, 2 excluded" in text


@pytest.mark.parametrize("trials, folds", [(9, 6), (10, 5)])
def test_no_estimate_below_either_threshold(trials, folds):
    matrix = rows(np.ones((trials, folds)))
    matrix.append({"trial_id": trials, "state": "pruned", "scores": [None] * folds})
    summary = backtest_overfitting(matrix)
    assert summary["probability"] is None
    assert summary["excluded_trials"] == 1
    assert "Probability of backtest overfitting" not in card(summary)


def test_odd_fold_count_groups_adjacent_folds_without_discarding_either_end():
    # The first two columns average to +1. Every three-block selection
    # then has exactly the opposite ranking on the three other blocks.
    matrix = np.outer(np.arange(10), [3, -1, 1, 1, -1, -1, -1])
    summary = backtest_overfitting(rows(matrix))
    assert summary["blocks"] == 6
    assert summary["probability"] == 1.0


def test_ties_do_not_reward_input_order():
    # If the first fold is held out, the two winners tie in selection
    # but only one falls below the median. Otherwise the first trial wins
    # outright and stays above the median. Hence 1/2 * 1/2 = 1/4.
    matrix = np.zeros((10, 6))
    matrix[:2] = 1
    matrix[1, 0] = -3
    for ordered in (matrix, matrix[::-1]):
        assert backtest_overfitting(rows(ordered))["probability"] == 0.25

    tied = backtest_overfitting(rows(np.ones((10, 14))))
    assert tied["blocks"] == 12
    assert tied["probability"] == 0.5
