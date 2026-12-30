"""Regression tests for the second holdout in pipeline training (#562)."""

import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def _split(engine, rows, **options):
    context = {"df": pd.DataFrame({"x": range(rows), "target": range(rows)})}
    step = PipelineStep(
        "split", "Split", StepType.SPLIT_DATA, {"target_column": "target", **options}
    )
    engine._handle_split_data(step, context)
    return context


def _train(engine, context):
    step = PipelineStep(
        "train", "Train", StepType.TRAIN_MODEL, {"task": "regression", "n_trials": 1}
    )
    engine._handle_train_model(step, context)


@pytest.mark.parametrize(
    "options", [{"test_size": 0.2}, {"test_size": 0.25, "timestamp_column": "x"}]
)
def test_pipeline_fits_entire_training_partition(tmp_path, options):
    engine = PipelineEngine(output_dir=str(tmp_path))
    context = _split(engine, 100, **options)
    _train(engine, context)
    trainer = context["trainer"]
    assert trainer.stability_reference["rows"] == len(context["X_train"])
    assert trainer.validation_info["tuning"] == "inner_split"
    pd.testing.assert_frame_equal(trainer.holdout_features_, context["X_test"])


def test_pipeline_does_not_fall_back_to_tuning_on_test_rows(tmp_path):
    engine = PipelineEngine(output_dir=str(tmp_path))
    context = _split(engine, 20)
    with pytest.raises(ValueError, match="Cannot tune without using the test set"):
        _train(engine, context)
