"""Tests for the feature-engineering step of the pipeline engine."""

import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def run_step(tmp_path, df, **config):
    step = PipelineStep(
        id="f",
        name="fe",
        step_type=StepType.FEATURE_ENGINEERING,
        config={"target_column": "y", **config},
    )
    context = {"df": df}
    PipelineEngine(output_dir=str(tmp_path))._handle_feature_engineering(step, context)
    return context


def build_features(tmp_path, df):
    return run_step(tmp_path, df, datetime_columns=["d"])["df"]


@pytest.mark.parametrize(
    ("periods", "as_text"),
    [
        pytest.param(20, True, id="text-label-encoding-path"),
        pytest.param(5, True, id="text-one-hot-path"),
        pytest.param(20, False, id="datetime64"),
    ],
)
def test_datetime_columns_become_date_features(tmp_path, periods, as_text):
    dates = pd.date_range("2024-01-30", periods=periods)
    df = pd.DataFrame({"d": dates.astype(str) if as_text else dates, "y": range(periods)})

    result = build_features(tmp_path, df)

    # No "d" column and no "d_2024-..." dummy columns are left behind.
    assert list(result.columns) == ["y", "d_year", "d_month", "d_day", "d_dayofweek"]
    assert result["d_year"].tolist() == [2024] * periods
    assert result["d_month"].tolist() == dates.month.tolist()
    assert result["d_day"].tolist() == dates.day.tolist()
    assert result["d_dayofweek"].tolist() == dates.dayofweek.tolist()


def test_other_text_columns_are_still_encoded(tmp_path):
    df = pd.DataFrame({"d": ["2024-01-01", "2024-02-02"], "c": ["a", "b"], "y": [0, 1]})

    result = build_features(tmp_path, df)

    assert result["d_month"].tolist() == [1, 2]
    assert result["c_b"].tolist() == [False, True]
    assert "c" not in result.columns


@pytest.mark.parametrize(
    ("columns", "config"),
    [
        pytest.param({"y": [1, 2, 3]}, {}, id="only-target"),
        pytest.param(
            {"c": ["a", "b", "c"], "y": [1, 2, 3]},
            {"encode_categorical": False},
            id="text-features",
        ),
    ],
)
def test_scaling_is_skipped_without_numeric_features(tmp_path, columns, config):
    df = pd.DataFrame(columns)

    context = run_step(tmp_path, df.copy(), scale_features=True, **config)

    pd.testing.assert_frame_equal(context["df"], df)
    assert "scaler" not in context


def test_scaling_is_skipped_for_one_hot_encoded_features(tmp_path):
    df = pd.DataFrame({"c": ["a", "b", "a"], "y": [1, 2, 3]})

    context = run_step(tmp_path, df, scale_features=True)

    assert context["df"]["c_b"].tolist() == [False, True, False]
    assert context["df"]["y"].tolist() == [1, 2, 3]
    assert "scaler" not in context


def test_scaling_leaves_the_target_unchanged(tmp_path):
    df = pd.DataFrame({"x": [10.0, 20.0, 60.0], "y": [1, 2, 3]})

    context = run_step(tmp_path, df, scale_features=True)

    assert context["df"]["x"].mean() == pytest.approx(0)
    assert context["df"]["x"].std(ddof=0) == pytest.approx(1)
    assert context["df"]["y"].tolist() == [1, 2, 3]
    assert "scaler" in context
