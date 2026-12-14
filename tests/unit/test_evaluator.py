"""Unit tests for ModelEvaluator."""

import numpy as np
import pytest

from autoxgb.validation.evaluator import ModelEvaluator


def test_evaluator_classification_metrics():
    """Test classification metrics calculation."""
    y_true = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 0, 0, 1, 1])
    y_pred_proba = np.array(
        [
            [0.9, 0.1],
            [0.2, 0.8],
            [0.3, 0.7],
            [0.8, 0.2],
            [0.6, 0.4],
            [0.7, 0.3],
            [0.1, 0.9],
            [0.4, 0.6],
        ]
    )

    evaluator = ModelEvaluator(task="classification")
    metrics = evaluator.evaluate(y_true, y_pred, y_pred_proba)

    # Check all expected metrics exist
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "roc_auc" in metrics

    # Check values are in valid range
    for metric_name, value in metrics.items():
        if metric_name in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            assert 0.0 <= value <= 1.0


def test_evaluator_regression_metrics():
    """Test regression metrics calculation."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.2, 2.8, 4.3, 4.9])

    evaluator = ModelEvaluator(task="regression")
    metrics = evaluator.evaluate(y_true, y_pred)

    # Check all expected metrics exist
    assert "mae" in metrics
    assert "mse" in metrics
    assert "rmse" in metrics
    assert "r2" in metrics
    assert metrics["r2_score"] == metrics["r2"]

    # Check MAE is positive
    assert metrics["mae"] > 0.0

    # Check RMSE >= MAE
    assert metrics["rmse"] >= metrics["mae"]

    # Check R² is reasonable
    assert -1.0 <= metrics["r2"] <= 1.0


def test_evaluator_auto_task_detection():
    """Test automatic task type detection."""
    # Classification data (integers, limited unique values)
    y_class = np.array([0, 1, 0, 1, 1, 0])
    y_pred_class = np.array([0, 1, 1, 1, 1, 0])

    evaluator_auto = ModelEvaluator(task="auto")
    metrics_class = evaluator_auto.evaluate(y_class, y_pred_class)

    # Should detect classification
    assert "accuracy" in metrics_class

    # Regression data (continuous values)
    y_reg = np.array([1.5, 2.3, 3.7, 4.1, 5.9])
    y_pred_reg = np.array([1.6, 2.1, 3.9, 4.0, 5.8])

    evaluator_auto2 = ModelEvaluator(task="auto")
    metrics_reg = evaluator_auto2.evaluate(y_reg, y_pred_reg)

    # Should detect regression
    assert "mae" in metrics_reg
    assert "accuracy" not in metrics_reg


def test_evaluator_perfect_predictions():
    """Test metrics with perfect predictions."""
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0, 1])

    evaluator = ModelEvaluator(task="classification")
    metrics = evaluator.evaluate(y_true, y_pred)

    # Perfect predictions should give 1.0 for all metrics
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0


def test_evaluator_generate_report():
    """Test report generation."""
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 0, 0])

    evaluator = ModelEvaluator(task="classification")
    evaluator.evaluate(y_true, y_pred)

    report = evaluator.generate_report()

    # Check report content
    assert "Classification" in report
    assert "Accuracy" in report
    assert "Precision" in report
    assert "F1 Score" in report


def test_evaluator_multiclass_classification():
    """Test multiclass classification metrics."""
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 2, 2, 0, 1, 1])
    y_pred_proba = np.random.rand(9, 3)
    y_pred_proba = y_pred_proba / y_pred_proba.sum(axis=1, keepdims=True)

    evaluator = ModelEvaluator(task="classification")
    metrics = evaluator.evaluate(y_true, y_pred, y_pred_proba)

    # Should work for multiclass
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics


def test_evaluator_report_before_evaluate_raises_error():
    """Test that generating report before evaluation raises error."""
    evaluator = ModelEvaluator()

    with pytest.raises(ValueError, match="No metrics calculated"):
        evaluator.generate_report()
