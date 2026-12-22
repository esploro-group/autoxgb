"""Unit tests for TimeSeriesSplitter."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.validation.splitter import TimeSeriesSplitter, parse_gap


def test_time_series_splitter_basic():
    """Test basic time series splitting."""
    X = pd.DataFrame(np.random.randn(100, 5))

    splitter = TimeSeriesSplitter(n_splits=3)
    splits = list(splitter.split(X))

    # Should get 3 splits
    assert len(splits) == 3

    # Each split should have train and test indices
    for train_idx, test_idx in splits:
        assert len(train_idx) > 0
        assert len(test_idx) > 0


def test_time_series_splitter_chronological_order():
    """Test that splits maintain chronological order."""
    X = pd.DataFrame(np.random.randn(200, 5))

    splitter = TimeSeriesSplitter(n_splits=3)
    splits = list(splitter.split(X))

    for train_idx, test_idx in splits:
        # All train indices should be before all test indices
        assert train_idx.max() < test_idx.min()


def test_time_series_splitter_expanding_window():
    """Test expanding window behavior."""
    X = pd.DataFrame(np.random.randn(200, 5))

    splitter = TimeSeriesSplitter(n_splits=3, expanding_window=True)
    splits = list(splitter.split(X))

    train_sizes = [len(train_idx) for train_idx, _ in splits]

    # Train sizes should increase with expanding window
    assert train_sizes[0] < train_sizes[1] < train_sizes[2]


def test_time_series_splitter_sliding_window():
    """Test sliding window behavior."""
    X = pd.DataFrame(np.random.randn(200, 5))

    splitter = TimeSeriesSplitter(n_splits=3, expanding_window=False)
    splits = list(splitter.split(X))

    # All splits should exist
    assert len(splits) == 3


def test_time_series_splitter_with_gap():
    """Test gap parameter to avoid data leakage."""
    X = pd.DataFrame(np.random.randn(200, 5))
    gap = 10

    splitter = TimeSeriesSplitter(n_splits=3, gap=gap)
    splits = list(splitter.split(X))

    for train_idx, test_idx in splits:
        # Gap should exist between train and test
        assert test_idx.min() - train_idx.max() >= gap


def test_time_series_splitter_custom_test_size():
    """Test custom test size."""
    X = pd.DataFrame(np.random.randn(200, 5))
    test_size = 20

    splitter = TimeSeriesSplitter(n_splits=3, test_size=test_size)
    splits = list(splitter.split(X))

    for _, test_idx in splits:
        # Test size should match
        assert len(test_idx) == test_size


def test_time_series_splitter_get_n_splits():
    """Test get_n_splits method."""
    splitter = TimeSeriesSplitter(n_splits=5)
    assert splitter.get_n_splits() == 5


def test_time_series_splitter_insufficient_data():
    """Test error when not enough data for splits."""
    X = pd.DataFrame(np.random.randn(10, 5))

    splitter = TimeSeriesSplitter(n_splits=10, test_size=5)

    with pytest.raises(ValueError, match="Not enough samples"):
        list(splitter.split(X))


@pytest.mark.parametrize("n_splits", [1, 2.5, True, "3"])
def test_time_series_splitter_invalid_n_splits(n_splits):
    with pytest.raises(ValueError, match=r"n_splits must be an integer >= 2"):
        TimeSeriesSplitter(n_splits=n_splits)


@pytest.mark.parametrize("test_size", [0, -5, 1.5, True, "3"])
def test_time_series_splitter_invalid_test_size(test_size):
    with pytest.raises(ValueError, match=r"test_size must be an integer >= 1"):
        TimeSeriesSplitter(test_size=test_size)


def test_time_series_splitter_accepts_minimum_numpy_integer_sizes():
    splitter = TimeSeriesSplitter(n_splits=np.int64(2), test_size=np.int64(1))
    splits = list(splitter.split(np.arange(5).reshape(-1, 1)))

    assert len(splits) == 2
    for train_idx, test_idx in splits:
        assert len(test_idx) == 1
        assert train_idx.max() < test_idx.min()


def test_time_series_splitter_with_numpy_array():
    """Test that splitter works with numpy arrays."""
    X = np.random.randn(100, 5)

    splitter = TimeSeriesSplitter(n_splits=3)
    splits = list(splitter.split(X))

    assert len(splits) == 3


def test_time_series_splitter_no_overlap():
    """Test that train and test sets don't overlap."""
    X = pd.DataFrame(np.random.randn(200, 5))

    splitter = TimeSeriesSplitter(n_splits=5)
    splits = list(splitter.split(X))

    for train_idx, test_idx in splits:
        # No overlap between train and test
        assert len(set(train_idx) & set(test_idx)) == 0


def test_time_series_splitter_covers_all_data():
    """Test that all data is used across splits."""
    X = pd.DataFrame(np.random.randn(200, 5))

    splitter = TimeSeriesSplitter(n_splits=5)
    splits = list(splitter.split(X))

    all_indices = set()
    for train_idx, test_idx in splits:
        all_indices.update(train_idx)
        all_indices.update(test_idx)

    # Should use most of the data
    coverage = len(all_indices) / len(X)
    assert coverage > 0.8  # At least 80% of data used


@pytest.mark.parametrize("expanding", [True, False])
def test_period_splits_keep_whole_observed_dates(expanding):
    dates = pd.bdate_range("2026-01-05", periods=31)
    times = dates.repeat(1 + np.arange(len(dates)) % 5).to_numpy()
    X = np.arange(len(times)).reshape(-1, 1)
    splitter = TimeSeriesSplitter(
        n_splits=3, gap=2, test_size=4, expanding_window=expanding, split_by="period"
    )
    folds = list(splitter.split(X, groups=times))
    assert len(folds) == 3
    for i, (train, test) in enumerate(folds):
        start = len(dates) - (3 - i) * 4
        first = 0 if expanding else start - 2 - 8
        np.testing.assert_array_equal(
            train, np.flatnonzero(np.isin(times, dates[first : start - 2]))
        )
        np.testing.assert_array_equal(
            test, np.flatnonzero(np.isin(times, dates[start : start + 4]))
        )
        assert dates.get_loc(times[train].max()) + 2 < dates.get_loc(times[test].min())
        assert not np.intersect1d(times[train], times[test]).size


def test_one_row_per_timestamp_has_identical_folds():
    X = np.arange(100).reshape(-1, 1)
    rows = TimeSeriesSplitter(n_splits=3, gap=2)
    periods = TimeSeriesSplitter(n_splits=3, gap=2, split_by="period")
    for original, grouped in zip(rows.split(X), periods.split(X, groups=X[:, 0]), strict=True):
        for a, b in zip(original, grouped, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "groups",
    [None, np.arange(3), np.array([1, 3, 1, 4]), np.array([1, 2, 3, np.nan])],
)
def test_periods_require_one_sorted_nonmissing_timestamp_per_row(groups):
    with pytest.raises(ValueError, match="timestamp"):
        list(
            TimeSeriesSplitter(n_splits=2, split_by="period").split(np.ones((4, 1)), groups=groups)
        )


def test_too_few_distinct_periods_for_folds():
    times = np.repeat(np.arange(5), 100)
    with pytest.raises(ValueError, match="Not enough"):
        list(TimeSeriesSplitter(n_splits=3, gap=1, split_by="period").split(times, groups=times))


def test_duration_weekend_and_exact_cutoff():
    times = pd.bdate_range("2026-01-01", "2026-01-13").to_numpy()

    def ends(gap):
        cv = TimeSeriesSplitter(n_splits=2, test_size=1, split_by="period", gap=gap)
        return [(times[tr[-1]], times[te[0]]) for tr, te in cv.split(times, groups=times)]

    # Friday is eligible for Monday. For Tuesday, Monday lies exactly on the cutoff.
    thu, fri, mon, tue = times[-4:]
    assert ends("1D") == [(fri, mon), (fri, tue)]
    assert ends(1) == [(thu, mon), (fri, tue)]


@pytest.mark.parametrize("mode", ["row", "period"])
@pytest.mark.parametrize("expanding", [True, False])
def test_duration_preserves_windows(mode, expanding):
    times = pd.bdate_range("2026-01-01", periods=30).repeat([1, 2, 3] * 10).to_numpy()

    def windows(gap):
        cv = TimeSeriesSplitter(n_splits=3, split_by=mode, expanding_window=expanding, gap=gap)
        return list(cv.split(times, groups=times))

    actual = windows("36h")
    assert len(actual) == 3
    for (train, test), (past, expected) in zip(actual, windows(0), strict=True):
        np.testing.assert_array_equal(test, expected)
        cutoff = times[test[0]] - np.timedelta64(36, "h")
        np.testing.assert_array_equal(train, past[times[past] < cutoff])


@pytest.mark.parametrize(
    "groups", [None, np.arange(12), pd.date_range("2026-01-01", periods=12)[::-1].to_numpy()]
)
def test_duration_requires_sorted_timestamps(groups):
    with pytest.raises(ValueError, match="timestamp"):
        list(TimeSeriesSplitter(gap="1D").split(np.arange(12), groups=groups))


@pytest.mark.parametrize("mode", ["row", "period"])
@pytest.mark.parametrize(
    "n,k,horizon,embargo", [(20, 4, 2, 1), (31, 5, 3, 2), (13, 3, 0, 0), (15, 3, 1, 0)]
)
def test_purged_closed_intervals_and_complete_coverage(mode, n, k, horizon, embargo):
    from autoxgb.validation import PurgedKFold

    periods = np.arange(n)
    units = np.repeat(periods, 1 + periods % 3) if mode == "period" else periods
    times = pd.bdate_range("2026-01-01", periods=n).to_numpy()[units]
    cv = PurgedKFold(n_splits=k, label_horizon=horizon, embargo=embargo, split_by=mode)
    folds = list(cv.split(units, groups=times if mode == "period" else None))
    assert len(folds) == cv.get_n_splits() == k
    np.testing.assert_array_equal(np.concatenate([te for _, te in folds]), np.arange(len(units)))
    for (train, test), block in zip(folds, np.array_split(periods, k), strict=True):
        np.testing.assert_array_equal(test, np.flatnonzero(np.isin(units, block)))
        # Compare closed label intervals directly, independent of the splitter's slices.
        overlaps = (units + horizon >= block[0]) & (units <= block[-1] + horizon)
        banned = (units > block[-1] + horizon) & (units <= block[-1] + horizon + embargo)
        np.testing.assert_array_equal(train, np.flatnonzero(~(overlaps | banned)))
        assert not np.intersect1d(times[train], times[test]).size


def test_purged_requires_usable_folds_and_periods():
    from autoxgb.validation import PurgedKFold

    X = np.arange(12)
    for params in (
        {"n_splits": 1},
        {"n_splits": 13},
        {"label_horizon": -1},
        {"embargo": -1},
        {"label_horizon": 1.5},
        {"split_by": "month"},
    ):
        with pytest.raises(ValueError):
            list(PurgedKFold(**params).split(X))
    with pytest.raises(ValueError, match="fold 0"):
        list(PurgedKFold(n_splits=2, label_horizon=3, embargo=3).split(X))
    for groups in (None, np.arange(11), X[::-1]):
        with pytest.raises(ValueError, match="timestamp"):
            list(PurgedKFold(split_by="period").split(X, groups=groups))


def test_parse_gap_rejects_booleans():
    """Booleans are not gaps, matching n_splits and test_size."""
    for value in (True, False, np.bool_(True)):
        with pytest.raises(
            ValueError,
            match="gap must be a non-negative integer or a positive duration such as '1D'",
        ):
            parse_gap(value)
    with pytest.raises(ValueError, match="gap must be a non-negative integer"):
        TimeSeriesSplitter(gap=True)


def test_parse_gap_accepts_integers_and_durations():
    """Valid gaps keep their existing meanings."""
    assert parse_gap(0) == (0, None)
    assert parse_gap(3) == (3, None)
    assert parse_gap(np.int64(3)) == (3, None)
    assert parse_gap("1D") == (0, pd.Timedelta("1D"))
