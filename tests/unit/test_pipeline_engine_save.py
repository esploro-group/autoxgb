"""The save_model step keeps one model file per run."""

from pathlib import Path

import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer
from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import Pipeline, PipelineStatus, PipelineStep, StepType


@pytest.fixture(scope="module")
def trainers():
    X = pd.DataFrame({"x": range(40)})
    targets = (pd.Series([0, 1] * 20), pd.Series([1, 0] * 20))
    return [AutoXGBTrainer(task="classification", n_trials=1).fit(X, y) for y in targets]


def save(engine, context, **config):
    step = PipelineStep(id="save", name="save", step_type=StepType.SAVE_MODEL, config=config)
    run = engine.run(Pipeline(name="save", steps=[step]), context)
    assert run.status == PipelineStatus.COMPLETED, run.error
    return run, Path(run.step_results["save"].output["model_path"])


@pytest.mark.parametrize("reuse_context", [False, True])
def test_a_second_run_keeps_the_first_model(tmp_path, trainers, reuse_context):
    engine = PipelineEngine(output_dir=str(tmp_path))
    context = {"trainer": trainers[0]}
    first, first_path = save(engine, context)
    saved = first_path.read_bytes()

    context = context if reuse_context else {}
    context["trainer"] = trainers[1]
    second, second_path = save(engine, context)

    assert first_path == tmp_path / f"model_{first.id}.pkl"
    assert second_path == tmp_path / f"model_{second.id}.pkl"
    assert first_path.read_bytes() == saved


def test_every_step_reads_the_id_of_its_own_run(tmp_path):
    seen = []
    step = PipelineStep(
        id="read",
        name="read",
        step_type=StepType.CUSTOM,
        config={"function": lambda context, config: seen.append(context["run_id"])},
    )
    context = {"run_id": "nightly"}

    engine = PipelineEngine(output_dir=str(tmp_path))
    runs = [engine.run(Pipeline(name="read", steps=[step]), context) for _ in range(2)]

    assert seen == [run.id for run in runs]


def test_an_explicit_output_path_wins(tmp_path, trainers):
    engine = PipelineEngine(output_dir=str(tmp_path))
    chosen = tmp_path / "chosen.pkl"

    assert save(engine, {"trainer": trainers[0]}, output_path=str(chosen))[1] == chosen
    assert [path.name for path in tmp_path.glob("*.pkl")] == ["chosen.pkl"]
