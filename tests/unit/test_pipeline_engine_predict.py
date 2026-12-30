"""Which rows a pipeline predict step uses."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepStatus, StepType


class Trainer:
    def predict(self, X):
        return np.zeros(len(X))


def rows(n):
    return pd.DataFrame({"a": range(n)})


def predict_step(**config):
    return PipelineStep(id="p", name="predict", step_type=StepType.PREDICT, config=config)


def test_predict_data_dataframe_is_used(tmp_path):
    context = {"trainer": Trainer(), "predict_data": rows(3), "X_test": rows(5)}

    result = PipelineEngine(output_dir=str(tmp_path))._execute_step(predict_step(), context)

    assert result.status == StepStatus.COMPLETED, result.error
    assert result.output == {"n_predictions": 3}


def test_config_data_wins(tmp_path):
    context = {"trainer": Trainer(), "predict_data": rows(3), "X_test": rows(5)}

    output = PipelineEngine(output_dir=str(tmp_path))._handle_predict(
        predict_step(data=rows(2)), context
    )

    assert output == {"n_predictions": 2}


def test_no_data_is_an_error(tmp_path):
    engine = PipelineEngine(output_dir=str(tmp_path))

    with pytest.raises(ValueError, match="No data to predict on"):
        engine._handle_predict(predict_step(), {"trainer": Trainer()})
