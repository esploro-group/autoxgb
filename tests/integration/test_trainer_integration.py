"""Integration tests for the AutoXGBTrainer workflow."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, r2_score

from autoxgb import AutoXGBTrainer


def test_classification_end_to_end(sample_classification_data, temp_dir):
    """Test complete classification workflow."""
    df = sample_classification_data

    X = df.drop("target", axis=1)
    y = df["target"]

    # Initialize trainer with minimal trials for speed
    trainer = AutoXGBTrainer(task="classification", n_trials=5, random_seed=42)

    # Fit the model
    trainer.fit(X, y, test_size=0.3)

    # Check model was trained
    assert trainer.model is not None
    assert trainer.preprocessor is not None
    assert trainer.best_params is not None
    assert trainer.training_metrics is not None

    # Check task detection
    assert trainer.task == "classification"

    # Make predictions
    predictions = trainer.predict(X)
    assert len(predictions) == len(y)

    # Get probabilities
    probabilities = trainer.predict_proba(X)
    assert probabilities.shape[0] == len(y)
    assert probabilities.shape[1] == 2  # Binary classification

    # Check reasonable accuracy
    accuracy = accuracy_score(y, predictions)
    assert accuracy > 0.5  # Better than random

    # Test save/load
    model_path = temp_dir / "classification_model.pkl"
    trainer.save(model_path)

    # Load and test
    loaded_trainer = AutoXGBTrainer.load(model_path)
    loaded_predictions = loaded_trainer.predict(X)

    # Predictions should match
    np.testing.assert_array_equal(predictions, loaded_predictions)


def test_regression_end_to_end(sample_regression_data, temp_dir):
    """Test complete regression workflow."""
    df = sample_regression_data

    X = df.drop("target", axis=1)
    y = df["target"]

    # Initialize trainer with auto task detection
    trainer = AutoXGBTrainer(task="auto", n_trials=5, random_seed=42)

    # Fit the model
    trainer.fit(X, y, test_size=0.3)

    # Check model was trained
    assert trainer.model is not None
    assert trainer.preprocessor is not None
    assert trainer.training_metrics is not None

    # Check task was auto-detected as regression
    assert trainer.task == "regression"

    # Make predictions
    predictions = trainer.predict(X)
    assert len(predictions) == len(y)

    # Check R² score
    r2 = r2_score(y, predictions)
    assert r2 > 0.0  # Model should explain some variance

    # Test save/load
    model_path = temp_dir / "regression_model.pkl"
    trainer.save(model_path)

    # Load and verify
    loaded_trainer = AutoXGBTrainer.load(model_path)
    assert loaded_trainer.task == "regression"
    assert loaded_trainer.best_params == trainer.best_params


def test_predict_proba_raises_for_regression(sample_regression_data):
    """Test that predict_proba raises error for regression tasks."""
    df = sample_regression_data

    X = df.drop("target", axis=1)
    y = df["target"]

    trainer = AutoXGBTrainer(task="regression", n_trials=3, random_seed=42)
    trainer.fit(X, y)

    with pytest.raises(ValueError, match="only available for classification"):
        trainer.predict_proba(X)


def test_predict_before_fit_raises_error(sample_classification_data):
    """Test that predict raises error before fitting."""
    df = sample_classification_data
    X = df.drop("target", axis=1)

    trainer = AutoXGBTrainer(task="classification")

    with pytest.raises(ValueError, match="Model not fitted"):
        trainer.predict(X)


def test_predict_reports_missing_model_inputs(sample_classification_data):
    """A scoring frame missing training columns fails before XGBoost sees it."""
    df = sample_classification_data
    X = df.drop("target", axis=1)
    y = df["target"]

    trainer = AutoXGBTrainer(task="classification", n_trials=1, random_seed=42)
    trainer.fit(X, y)

    incomplete = X.drop(columns=["feature_1", "feature_3"])
    for predict in (trainer.predict, trainer.predict_proba):
        with pytest.raises(ValueError, match="Missing model inputs.*feature_1.*feature_3"):
            predict(incomplete)


def test_training_metrics_populated(sample_classification_data):
    """Test that training metrics are properly populated."""
    df = sample_classification_data

    X = df.drop("target", axis=1)
    y = df["target"]

    trainer = AutoXGBTrainer(task="classification", n_trials=3, random_seed=42)
    trainer.fit(X, y)

    # Check metrics exist
    assert trainer.training_metrics is not None
    assert "accuracy" in trainer.training_metrics
    assert "precision" in trainer.training_metrics
    assert "recall" in trainer.training_metrics
    assert "f1_score" in trainer.training_metrics

    # Check all metrics are between 0 and 1
    for metric_name, value in trainer.training_metrics.items():
        if metric_name in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            assert 0.0 <= value <= 1.0, f"{metric_name} should be between 0 and 1"
