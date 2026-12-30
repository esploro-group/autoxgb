"""Regression test for pipeline train_model best_params reporting (#555)."""

import pandas as pd

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def test_train_model_reports_best_params(tmp_path):
    engine = PipelineEngine(output_dir=str(tmp_path))
    context = {"df": pd.DataFrame({"x": range(100), "target": range(100)})}
    split = PipelineStep("split", "Split", StepType.SPLIT_DATA, {"target_column": "target"})
    engine._handle_split_data(split, context)

    train = PipelineStep(
        "train", "Train", StepType.TRAIN_MODEL, {"task": "regression", "n_trials": 1}
    )
    output = engine._handle_train_model(train, context)

    assert isinstance(output["best_params"], dict)
    assert output["best_params"]
