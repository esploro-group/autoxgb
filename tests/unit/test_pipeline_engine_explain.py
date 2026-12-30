"""The explain step of the pipeline engine."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import Pipeline, PipelineStep, StepStatus, StepType


def frame(n_features, rows=120):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"f{i}": rng.normal(size=rows) for i in range(n_features)})
    df["city"] = rng.choice(["a", "b"], size=rows)
    df["y"] = (df["f0"] > 0).astype(int)
    return df


def run_pipeline(tmp_path, df):
    """load_data -> split_data -> train_model -> evaluate -> explain, as in issue #554."""
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    steps = [
        (StepType.LOAD_DATA, {"filepath": str(path)}),
        (StepType.SPLIT_DATA, {"target_column": "y"}),
        (StepType.TRAIN_MODEL, {"n_trials": 1}),
        (StepType.EVALUATE, {}),
        (StepType.EXPLAIN, {}),
    ]
    pipeline = Pipeline(name="tiny")
    previous = []
    for step_type, config in steps:
        pipeline.add_step(
            PipelineStep(
                id=step_type.value,
                name=step_type.value,
                step_type=step_type,
                config=config,
                depends_on=previous,
            )
        )
        previous = [step_type.value]
    return PipelineEngine(output_dir=str(tmp_path / "out")).run(pipeline)


# 3 numeric features and 2 one-hot columns are below the limit of 20 features, 24 + 2 above it.
@pytest.mark.parametrize(("n_features", "expected"), [(3, 5), (24, 20)])
def test_pipeline_runs_through_explain(tmp_path, n_features, expected):
    run = run_pipeline(tmp_path, frame(n_features))

    failed = {k: r.error for k, r in run.step_results.items() if r.status != StepStatus.COMPLETED}
    assert failed == {}
    importance = run.context["feature_importance"]
    assert len(importance) == expected
    assert importance[0]["feature"] == "f0"
    values = [row["importance"] for row in importance]
    assert values == sorted(values, reverse=True)
    assert run.step_results["explain"].output == {"top_features": importance[:10]}


def test_explain_without_test_data_is_an_error(tmp_path):
    step = PipelineStep(id="e", name="explain", step_type=StepType.EXPLAIN)

    with pytest.raises(ValueError, match="Test data not found"):
        PipelineEngine(output_dir=str(tmp_path))._handle_explain(step, {"trainer": object()})
