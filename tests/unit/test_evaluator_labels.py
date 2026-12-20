"""Binary metrics should be independent of how the two classes are named."""

import numpy as np
import pytest

from autoxgb.validation.evaluator import ModelEvaluator


@pytest.mark.parametrize("task", ["classification", "auto"])
@pytest.mark.parametrize("labels", [[0, 1], ["no", "yes"]])
def test_binary_class_labels(task, labels):
    classes = np.array(labels)
    y_true = classes[[0, 1, 0, 1]]
    y_pred = classes[[0, 1, 1, 1]]
    scores = np.array([0.1, 0.9, 0.6, 0.8])

    metrics = ModelEvaluator(task).evaluate(y_true, y_pred, scores)

    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == pytest.approx(0.8)
    assert metrics["roc_auc"] == 1.0
    assert metrics["ks_statistic"] == 1.0
