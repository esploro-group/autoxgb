"""PipelineEngine preprocess steps leave the caller's DataFrame alone."""

import warnings

import numpy as np
import pandas as pd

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
