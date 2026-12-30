"""Test binary holdout bootstrap without training models."""

import json

import numpy as np
import pytest

from autoxgb.validation.holdout_intervals import bootstrap_holdout_intervals


def test_seeded_intervals_are_serializable_and_use_existing_tie_semantics():
    labels = np.tile([0, 1], 20)
    result = bootstrap_holdout_intervals(labels, np.full(40, 0.5), n_resamples=100)
    assert result == bootstrap_holdout_intervals(labels, np.full(40, 0.5), n_resamples=100)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["method"] == "stratified-row"
    assert result["intervals"]["roc_auc"] == [0.5, 0.5]
    assert result["intervals"]["brier_score"] == [0.25, 0.25]
    for pct in (1, 2, 5):
        assert result["intervals"][f"precision_at_{pct}pct"] == [0.5, 0.5]
        assert result["intervals"][f"recall_at_{pct}pct"] == [1, 1]


def test_period_blocks_cover_known_auc_and_fewer_periods_widen_interval():
    def simulate(size):
        # 80% of periods have positive score one; negatives always score zero.
        # With half credit for ties, the analytical AUC is .8+.2/2=.9.
        shock = np.resize([1, 1, 1, 1, 0], size)
        labels = np.tile([0, 1], size)
        scores = labels * np.repeat(shock, 2)
        result = bootstrap_holdout_intervals(
            labels, scores, periods=np.repeat(np.arange(size), 2), n_resamples=199
        )
        low, high = result["intervals"]["roc_auc"]
        assert low < 0.9 < high
        assert result["periods"] == size
        return high - low

    assert simulate(20) > simulate(60)


def test_low_class_counts_and_too_few_periods_have_reasons():
    y = np.tile([0, 1], 20)
    p = y.astype(float)
    few_positive = bootstrap_holdout_intervals(y[:10], p[:10], n_resamples=100)
    few_periods = bootstrap_holdout_intervals(y, p, periods=np.zeros(40), n_resamples=100)
    for result, expected in ((few_positive, "class"), (few_periods, "periods")):
        assert result["intervals"] == {}
        assert expected in result["reason"]
        assert result["n_valid"] == 0


def test_concentrated_positive_period_omits_biased_resamples():
    labels = np.repeat([1] + [0] * 19, 10)
    periods = np.repeat(np.arange(20), 10)
    result = bootstrap_holdout_intervals(labels, labels, periods=periods, n_resamples=200)
    assert 0 < result["n_valid"] < 180
    assert result["intervals"] == {}
    assert "both classes" in result["reason"]


@pytest.mark.parametrize("period", [[], np.tile([0, 1], 20), [None] * 40])
def test_rejects_inconsistent_periods(period):
    labels = np.tile([0, 1], 20)
    with pytest.raises(ValueError):
        bootstrap_holdout_intervals(labels, labels, periods=np.asarray(period))


@pytest.mark.parametrize("n_resamples", [500.0, 150.5, "500", True])
def test_rejects_non_integer_n_resamples(n_resamples):
    labels = np.tile([0, 1], 20)
    with pytest.raises(ValueError, match="n_resamples must be an integer >= 100"):
        bootstrap_holdout_intervals(labels, labels, n_resamples=n_resamples)


@pytest.mark.parametrize("seed", [1.5, "3", True])
def test_rejects_non_integer_seed(seed):
    labels = np.tile([0, 1], 20)
    with pytest.raises(ValueError, match="seed must be an integer"):
        bootstrap_holdout_intervals(labels, labels, n_resamples=100, seed=seed)


def test_numpy_integer_arguments_are_json_serializable():
    labels = np.tile([0, 1], 20)
    result = bootstrap_holdout_intervals(
        labels, labels, n_resamples=np.int64(100), seed=np.int64(3)
    )
    assert type(result["n_resamples"]) is int
    assert type(result["seed"]) is int
    assert result["n_resamples"] == 100
    assert result["seed"] == 3
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_cutoffs_are_recomputed_after_original_leaders_are_excluded(monkeypatch):
    labels = np.zeros(40, dtype=int)
    labels[4:16] = 1
    scores = np.linspace(1, 0, 40)
    periods = np.repeat(np.arange(10), 4)

    class Resampler:
        def integers(self, _high, *, size):
            assert size == 10
            return np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 9])

    monkeypatch.setattr(np.random, "default_rng", lambda _seed: Resampler())
    result = bootstrap_holdout_intervals(labels, scores, periods=periods, seed=7, n_resamples=100)
    assert scores[4] < np.quantile(scores, 0.95)
    assert result["periods"] == result["min_periods"] == 10
    assert result["seed"] == 7 and result["n_resamples"] == 100
    for pct, hits in [(1, 1), (2, 1), (5, 2)]:
        assert result["intervals"][f"precision_at_{pct}pct"] == [1.0, 1.0]
        assert result["intervals"][f"recall_at_{pct}pct"] == [hits / 12] * 2
