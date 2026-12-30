"""Metrics belong to the step that produced them."""

from unittest.mock import Mock

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import Pipeline, PipelineStatus, PipelineStep, StepType


def test_save_does_not_inherit_evaluation_metrics(tmp_path):
    trainer = Mock(task="classification")
    trainer.predict.return_value = [0, 1]
    pipeline = Pipeline(
        name="evaluate and save",
        steps=[
            PipelineStep(id="eval", name="evaluate", step_type=StepType.EVALUATE),
            PipelineStep(
                id="save", name="save", step_type=StepType.SAVE_MODEL, depends_on=["eval"]
            ),
        ],
    )
    context = {"trainer": trainer, "X_test": [[0], [1]], "y_test": [0, 1]}

    run = PipelineEngine(output_dir=str(tmp_path)).run(pipeline, context)

    assert run.status == PipelineStatus.COMPLETED, run.error
    assert run.step_results["save"].metrics == {}
    assert run.step_results["eval"].metrics == {"accuracy": 1.0, "f1_score": 1.0}
    assert run.context["metrics"] == run.step_results["eval"].metrics
