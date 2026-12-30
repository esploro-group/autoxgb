"""Validation and dependency order for pipeline steps."""

import pandas as pd
import pytest

from autoxgb.pipelines.models import Pipeline, PipelineStep, StepResult, StepStatus, StepType


def test_repeated_step_ids_are_reported_once_each():
    pipeline = Pipeline(name="demo")
    for name, step_id in enumerate(["s1", "s2", "s1", "s1", "s2"]):
        pipeline.add_step(PipelineStep(id=step_id, name=str(name), step_type=StepType.LOAD_DATA))

    assert pipeline.validate() == [
        "Step id 's1' is used by more than one step",
        "Step id 's2' is used by more than one step",
    ]


def test_distinct_steps_run_in_dependency_order():
    load = PipelineStep(id="s1", name="Load data", step_type=StepType.LOAD_DATA)
    train = PipelineStep(
        id="s2", name="Train model", step_type=StepType.TRAIN_MODEL, depends_on=["s1"]
    )
    pipeline = Pipeline(name="demo")
    pipeline.add_step(train)
    pipeline.add_step(load)

    assert pipeline.validate() == []
    assert pipeline.get_execution_order() == [load, train]


@pytest.mark.parametrize("output", [0, False, "", [], {}, pd.DataFrame({"x": [1]})])
def test_step_to_dict_preserves_non_none_output(output):
    step = PipelineStep(id="custom", name="Custom", step_type=StepType.CUSTOM)
    step.result = StepResult(status=StepStatus.COMPLETED, output=output)

    assert step.to_dict()["result"]["output"] == str(output)[:500]


def test_step_to_dict_preserves_absent_output():
    step = PipelineStep(id="custom", name="Custom", step_type=StepType.CUSTOM)
    assert step.to_dict()["result"] is None

    step.result = StepResult(status=StepStatus.COMPLETED)
    assert step.to_dict()["result"]["output"] is None
