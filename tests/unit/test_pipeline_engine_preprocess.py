"""PipelineEngine preprocess steps and missing-value handling."""

import warnings

import numpy as np
import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def test_preprocess_leaves_the_caller_dataframe_unchanged(tmp_path):
    engine = PipelineEngine(output_dir=str(tmp_path))
    mine = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    context = {"data": mine}

    engine._handle_load_data(
        PipelineStep(id="load", name="load_data", step_type=StepType.LOAD_DATA), context
    )
    engine._handle_preprocess(
        PipelineStep(id="preprocess", name="preprocess", step_type=StepType.PREPROCESS),
        context,
    )

    assert mine["a"].tolist()[0] == 1.0
    assert np.isnan(mine["a"].tolist()[1])
    assert mine["a"].tolist()[2] == 3.0
    assert context["df"]["a"].tolist() == [1.0, 2.0, 3.0]


def test_preprocess_fills_without_a_future_warning(tmp_path):
    engine = PipelineEngine(output_dir=str(tmp_path))
    context = {"df": pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", None, "x"]})}

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        engine._handle_preprocess(
            PipelineStep(id="preprocess", name="preprocess", step_type=StepType.PREPROCESS),
            context,
        )

    assert context["df"]["a"].tolist() == [1.0, 2.0, 3.0]
    assert context["df"]["b"].tolist() == ["x", "x", "x"]


def preprocess(tmp_path, values, **config):
    step = PipelineStep(id="prep", name="prep", step_type=StepType.PREPROCESS, config=config)
    context = {"df": pd.DataFrame({"a": values})}
    PipelineEngine(output_dir=str(tmp_path))._handle_preprocess(step, context)
    return context["df"]["a"]


@pytest.mark.parametrize("dtype", ["float32", "Int32", "Int64", "Float64"])
@pytest.mark.parametrize("strategy, expected", [("mean", 4), ("median", 3), ("zero", 0)])
def test_numeric_columns_use_requested_fill(tmp_path, dtype, strategy, expected):
    # Nullable integers support gaps, and the mode (1) differs from every fill.
    values = pd.Series([1, 1, 3, 5, 10, None], dtype=dtype)
    result = preprocess(tmp_path, values, missing_strategy=strategy)
    assert result.iloc[-1] == expected


@pytest.mark.parametrize("dtype", ["Int32", "Int64"])
@pytest.mark.parametrize("strategy", ["mean", "median"])
def test_nullable_integers_keep_fractional_fill(tmp_path, dtype, strategy):
    values = pd.Series([1, 2, None], dtype=dtype)
    result = preprocess(tmp_path, values, missing_strategy=strategy)
    assert result.tolist() == [1, 2, 1.5]


def test_boolean_column_uses_mode(tmp_path):
    values = pd.Series([True, False, True, None], dtype="boolean")
    result = preprocess(tmp_path, values, missing_strategy="mean")
    assert result.tolist() == [True, False, True, True]


@pytest.mark.parametrize("dtype", ["boolean", "datetime64[ns]"])
def test_preprocess_preserves_typed_columns_without_a_mode(tmp_path, dtype):
    values = pd.Series([None, None], name="a", dtype=dtype)
    pd.testing.assert_series_equal(preprocess(tmp_path, values), values)


@pytest.mark.parametrize("categories", [[], ["unknown", "known"]])
def test_preprocess_fills_empty_categorical_columns(tmp_path, categories):
    values = pd.Series(pd.Categorical([None, None], categories=categories))
    result = preprocess(tmp_path, values)
    assert result.tolist() == ["unknown", "unknown"]
    assert isinstance(result.dtype, pd.CategoricalDtype)
    assert result.cat.categories.tolist() == (categories or ["unknown"])


def test_preprocess_fills_empty_string_columns(tmp_path):
    values = pd.Series([None, None], dtype="string")
    result = preprocess(tmp_path, values)
    assert result.tolist() == ["unknown", "unknown"]
    assert result.dtype == values.dtype


@pytest.mark.parametrize("values", [[1.0, None, 3.0], [1.0, 2.0, 3.0]])
def test_unknown_missing_strategy_raises_even_without_gaps(tmp_path, values):
    with pytest.raises(ValueError, match="Unknown missing_strategy 'meen'"):
        preprocess(tmp_path, values, missing_strategy="meen")


@pytest.mark.parametrize("strategy, expected", [("mean", 4.0), ("median", 2.0), ("zero", 0.0)])
def test_missing_strategy_fills_numeric_gap(tmp_path, strategy, expected):
    result = preprocess(tmp_path, [1.0, None, 2.0, 9.0], missing_strategy=strategy)
    assert result.tolist() == [1.0, expected, 2.0, 9.0]


def test_disabled_missing_handling_ignores_strategy(tmp_path):
    result = preprocess(tmp_path, [1.0, None], handle_missing=False, missing_strategy="meen")
    assert pd.isna(result.iloc[1])


@pytest.mark.parametrize("handle_missing", [True, False])
def test_missing_ratio_drops_only_columns_above_threshold(tmp_path, handle_missing):
    df = pd.DataFrame(
        {
            "a": [1.0, None, None, None],
            "b": [1.0, 2.0, 3.0, 4.0],
            "at_threshold": [1.0, None, 3.0, None],
        }
    )
    context = {"df": df}
    step = PipelineStep(
        id="prep",
        name="prep",
        step_type=StepType.PREPROCESS,
        config={"max_missing_ratio": 0.5, "handle_missing": handle_missing},
    )
    result = PipelineEngine(output_dir=str(tmp_path))._handle_preprocess(step, context)

    assert result["columns_removed"] == 1
    expected = df[["b", "at_threshold"]]
    if handle_missing:
        expected = expected.fillna(2.0)
    pd.testing.assert_frame_equal(context["df"], expected)
