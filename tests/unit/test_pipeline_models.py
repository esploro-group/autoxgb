"""Validation and dependency order for pipeline steps."""

from autoxgb.pipelines.models import Pipeline, PipelineStep, StepType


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
