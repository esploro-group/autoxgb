"""Unit tests for SHAPAnalyzer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from autoxgb import AutoXGBTrainer

# Check if SHAP is available
try:
    from autoxgb.explainability.shap_analyzer import SHAPAnalyzer, SHAP_AVAILABLE
except ImportError:
    SHAP_AVAILABLE = False


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_initialization():
    """Test SHAP analyzer initialization."""
    # Train a simple model
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])

    trainer = AutoXGBTrainer(task="classification", n_trials=3, random_seed=42)
    trainer.fit(X_df, pd.Series(y))

    # Initialize analyzer
    analyzer = SHAPAnalyzer(trainer.model)
    assert analyzer.model is not None
    assert analyzer.explainer is None  # Not fitted yet


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_fit():
    """Test fitting SHAP analyzer."""
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])

    trainer = AutoXGBTrainer(task="classification", n_trials=3, random_state=42)
    trainer.fit(X_df, pd.Series(y))

    # Get encoded data
    X_encoded = trainer.preprocessor.transform(X_df)

    # Fit analyzer
    analyzer = SHAPAnalyzer(trainer.model)
    analyzer.fit(X_encoded, n_samples=50)

    assert analyzer.explainer is not None
    assert analyzer.feature_names is not None
    assert len(analyzer.feature_names) > 0


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_explain():
    """Test SHAP value calculation."""
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])

    trainer = AutoXGBTrainer(task="classification", n_trials=3, random_state=42)
    trainer.fit(X_df, pd.Series(y))

    X_encoded = trainer.preprocessor.transform(X_df)

    # Fit and explain
    analyzer = SHAPAnalyzer(trainer.model)
    analyzer.fit(X_encoded, n_samples=50)
    shap_values = analyzer.explain(X_encoded[:20])

    # Check SHAP values
    assert shap_values is not None
    assert shap_values.shape[0] == 20  # Number of samples
    assert shap_values.shape[1] == X_encoded.shape[1]  # Number of features


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_feature_importance():
    """Test feature importance calculation."""
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])

    trainer = AutoXGBTrainer(task="classification", n_trials=3, random_state=42)
    trainer.fit(X_df, pd.Series(y))

    X_encoded = trainer.preprocessor.transform(X_df)

    # Calculate feature importance
    analyzer = SHAPAnalyzer(trainer.model)
    analyzer.fit(X_encoded, n_samples=30)
    analyzer.explain(X_encoded[:20])

    importance_df = analyzer.get_feature_importance()

    # Check importance DataFrame
    assert len(importance_df) > 0
    assert "feature" in importance_df.columns
    assert "importance" in importance_df.columns
    assert all(importance_df["importance"] >= 0)  # Importance should be non-negative

    # Should be sorted by importance (descending)
    importances = importance_df["importance"].values
    assert all(importances[i] >= importances[i + 1] for i in range(len(importances) - 1))


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_explain_before_fit_raises_error():
    """Test that explain raises error before fitting."""
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])

    trainer = AutoXGBTrainer(task="classification", n_trials=3, random_state=42)
    trainer.fit(X_df, pd.Series(y))

    X_encoded = trainer.preprocessor.transform(X_df)

    analyzer = SHAPAnalyzer(trainer.model)

    with pytest.raises(ValueError, match="not fitted"):
        analyzer.explain(X_encoded)


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_importance_before_explain_raises_error():
    """Test that get_feature_importance raises error before explain."""
    X, y = make_classification(n_samples=100, n_features=10, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])

    trainer = AutoXGBTrainer(task="classification", n_trials=3, random_state=42)
    trainer.fit(X_df, pd.Series(y))

    X_encoded = trainer.preprocessor.transform(X_df)

    analyzer = SHAPAnalyzer(trainer.model)
    analyzer.fit(X_encoded)

    with pytest.raises(ValueError, match="No SHAP values calculated"):
        analyzer.get_feature_importance()


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_regression():
    """Test SHAP analyzer with regression model."""
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=100, n_features=10, random_state=42)
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])

    trainer = AutoXGBTrainer(task="regression", n_trials=3, random_state=42)
    trainer.fit(X_df, pd.Series(y))

    X_encoded = trainer.preprocessor.transform(X_df)

    # Should work for regression too
    analyzer = SHAPAnalyzer(trainer.model)
    analyzer.fit(X_encoded, n_samples=30)
    shap_values = analyzer.explain(X_encoded[:20])

    assert shap_values is not None
    assert shap_values.shape[0] == 20


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_multiclass_feature_importance():
    """Test feature importance averages over all classes for multiclass models."""
    import xgboost as xgb

    X, y = make_classification(
        n_samples=120, n_features=6, n_informative=4, n_classes=3, random_state=42
    )
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=feature_names)

    model = xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X_df, y)

    analyzer = SHAPAnalyzer(model)
    analyzer.fit(X_df)
    shap_values = analyzer.explain(X_df)

    raw_values = analyzer.explainer(X_df).values
    assert raw_values.ndim == 3
    assert raw_values.shape[2] == 3
    # Per-row values still use class 1
    np.testing.assert_allclose(shap_values, raw_values[:, :, 1])

    importance_df = analyzer.get_feature_importance().sort_values("feature")
    expected_df = pd.DataFrame(
        {"feature": feature_names, "importance": np.abs(raw_values).mean(axis=(0, 2))}
    ).sort_values("feature")
    np.testing.assert_allclose(importance_df["importance"].values, expected_df["importance"].values)


@pytest.mark.skipif(not SHAP_AVAILABLE, reason="SHAP not installed")
def test_shap_analyzer_binary_feature_importance_unchanged():
    """Test binary feature importance remains mean absolute SHAP of 2D values."""
    import xgboost as xgb

    X, y = make_classification(n_samples=100, n_features=6, n_informative=4, random_state=42)
    feature_names = [f"feature_{i}" for i in range(X.shape[1])]
    X_df = pd.DataFrame(X, columns=feature_names)

    model = xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X_df, y)

    analyzer = SHAPAnalyzer(model)
    analyzer.fit(X_df)
    shap_values = analyzer.explain(X_df)

    importance_df = analyzer.get_feature_importance().sort_values("feature")
    expected_df = pd.DataFrame(
        {"feature": feature_names, "importance": np.abs(shap_values).mean(axis=0)}
    ).sort_values("feature")
    np.testing.assert_allclose(importance_df["importance"].values, expected_df["importance"].values)


def test_shap_not_installed_error():
    """Test error when SHAP is not installed."""
    if SHAP_AVAILABLE:
        pytest.skip("SHAP is installed, skipping this test")

    from autoxgb.explainability.shap_analyzer import SHAPAnalyzer

    with pytest.raises(ImportError, match="SHAP is not installed"):
        SHAPAnalyzer(None)
