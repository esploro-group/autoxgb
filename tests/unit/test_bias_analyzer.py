"""Unit tests for BiasAnalyzer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from autoxgb.reporting.bias_analyzer import BiasAnalyzer


@pytest.fixture
def classification_bias_data():
    """Create classification data with bias."""
    np.random.seed(42)

    # Generate base data
    X, y = make_classification(n_samples=1000, n_features=10, random_state=42)

    # Create sensitive attribute with bias
    # Group A has better outcomes than Group B
    sensitive = np.random.choice(["Group_A", "Group_B"], 1000, p=[0.6, 0.4])

    # Create predictions with bias (Group A gets better predictions)
    predictions = y.copy()
    # Introduce errors more frequently for Group B
    group_b_mask = sensitive == "Group_B"
    flip_indices = np.random.choice(
        np.where(group_b_mask)[0], size=int(np.sum(group_b_mask) * 0.2), replace=False
    )
    predictions[flip_indices] = 1 - predictions[flip_indices]

    sensitive_df = pd.DataFrame({"group": sensitive})

    return predictions, y, sensitive_df


@pytest.fixture
def regression_bias_data():
    """Create regression data with bias."""
    np.random.seed(42)

    # Generate predictions and true values
    true_values = np.random.randn(1000) * 10 + 50
    predictions = true_values + np.random.randn(1000) * 2  # Add some noise

    # Create sensitive attribute
    sensitive = np.random.choice(["Group_A", "Group_B"], 1000)

    # Add bias: Group B predictions are systematically worse
    group_b_mask = sensitive == "Group_B"
    predictions[group_b_mask] += 5  # Systematic error for Group B

    sensitive_df = pd.DataFrame({"group": sensitive})

    return predictions, true_values, sensitive_df


def test_bias_analyzer_rejects_unknown_task_type(classification_bias_data):
    """Reject unknown or non-string task_type values instead of defaulting to regression."""
    predictions, true_labels, sensitive_features = classification_bias_data
    for bad in ("clasification", "", None, 123):
        with pytest.raises(
            ValueError,
            match="task_type must be 'classification' or 'regression'",
        ):
            BiasAnalyzer(predictions, true_labels, sensitive_features, task_type=bad)


@pytest.mark.parametrize("task_type", ["classification", "regression"])
@pytest.mark.parametrize("n_predictions, n_labels, n_rows", [(6, 6, 5), (6, 5, 6), (5, 6, 6)])
def test_bias_analyzer_rejects_mismatched_lengths(task_type, n_predictions, n_labels, n_rows):
    predictions = np.zeros(n_predictions, dtype=int)
    labels = np.zeros(n_labels, dtype=int)
    groups = pd.DataFrame({"group": ["A"] * n_rows})

    with pytest.raises(
        ValueError,
        match=(
            "predictions, true_labels and sensitive_features must have the same length, "
            f"got {n_predictions}, {n_labels} and {n_rows}"
        ),
    ):
        BiasAnalyzer(predictions, labels, groups, task_type=task_type)


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_bias_analyzer_accepts_matching_series_lengths(task_type):
    predictions = pd.Series([0, 1, 0, 1])
    labels = pd.Series([0, 1, 1, 0])
    groups = pd.DataFrame({"group": ["A", "A", "B", "B"]})

    metrics = BiasAnalyzer(predictions, labels, groups, task_type=task_type).analyze()

    assert metrics["group"]["group_metrics"]["A"]["size"] == 2
    assert metrics["group"]["group_metrics"]["B"]["size"] == 2


def test_bias_analyzer_initialization_classification(classification_bias_data):
    """Test bias analyzer initialization for classification."""
    predictions, true_labels, sensitive_features = classification_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    assert analyzer.task_type == "classification"
    assert len(analyzer.predictions) == len(true_labels)
    assert len(analyzer.sensitive_features) == len(predictions)


def test_bias_analyzer_initialization_regression(regression_bias_data):
    """Test bias analyzer initialization for regression."""
    predictions, true_labels, sensitive_features = regression_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="regression",
    )

    assert analyzer.task_type == "regression"


def test_analyze_classification_bias(classification_bias_data):
    """Test bias analysis for classification."""
    predictions, true_labels, sensitive_features = classification_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    results = analyzer.analyze()

    # Should have results for the 'group' attribute
    assert "group" in results

    group_results = results["group"]
    assert "group_metrics" in group_results
    assert "fairness_metrics" in group_results
    assert "summary" in group_results


def test_group_metrics_classification(classification_bias_data):
    """Test group metrics calculation for classification."""
    predictions, true_labels, sensitive_features = classification_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    results = analyzer.analyze()
    group_metrics = results["group"]["group_metrics"]

    # Should have metrics for both groups
    assert "Group_A" in group_metrics
    assert "Group_B" in group_metrics

    # Check Group A metrics
    group_a = group_metrics["Group_A"]
    assert "size" in group_a
    assert "accuracy" in group_a
    assert "precision" in group_a
    assert "recall" in group_a
    assert "f1_score" in group_a
    assert "selection_rate" in group_a

    # Check that metrics are valid
    assert 0 <= group_a["accuracy"] <= 1
    assert 0 <= group_a["precision"] <= 1
    assert 0 <= group_a["recall"] <= 1
    assert 0 <= group_a["f1_score"] <= 1


def test_fairness_metrics_classification(classification_bias_data):
    """Test fairness metrics for classification."""
    predictions, true_labels, sensitive_features = classification_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    results = analyzer.analyze()
    fairness = results["group"]["fairness_metrics"]

    # Check demographic parity
    assert "demographic_parity_ratio" in fairness
    assert "demographic_parity_difference" in fairness
    assert 0 <= fairness["demographic_parity_ratio"] <= 1

    # Check equal opportunity
    assert "equal_opportunity_difference" in fairness

    # Check overall fairness score
    assert "overall_fairness_score" in fairness
    assert 0 <= fairness["overall_fairness_score"] <= 100


def test_analyze_regression_bias(regression_bias_data):
    """Test bias analysis for regression."""
    predictions, true_labels, sensitive_features = regression_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="regression",
    )

    results = analyzer.analyze()

    assert "group" in results
    assert "group_metrics" in results["group"]
    assert "fairness_metrics" in results["group"]


def test_group_metrics_regression(regression_bias_data):
    """Test group metrics calculation for regression."""
    predictions, true_labels, sensitive_features = regression_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="regression",
    )

    results = analyzer.analyze()
    group_metrics = results["group"]["group_metrics"]

    # Check Group A metrics
    group_a = group_metrics["Group_A"]
    assert "size" in group_a
    assert "mae" in group_a
    assert "mse" in group_a
    assert "rmse" in group_a
    assert "r2" in group_a
    assert "mean_prediction" in group_a
    assert "mean_actual" in group_a


def test_fairness_metrics_regression(regression_bias_data):
    """Test fairness metrics for regression."""
    predictions, true_labels, sensitive_features = regression_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="regression",
    )

    results = analyzer.analyze()
    fairness = results["group"]["fairness_metrics"]

    # Check error parity metrics
    assert "mae_ratio" in fairness
    assert "mae_difference" in fairness
    assert "rmse_ratio" in fairness
    assert "rmse_difference" in fairness
    assert "r2_difference" in fairness

    # Check overall fairness score
    assert "overall_fairness_score" in fairness
    assert 0 <= fairness["overall_fairness_score"] <= 100


def test_multiple_sensitive_attributes():
    """Test with multiple sensitive attributes."""
    np.random.seed(42)

    predictions = np.random.choice([0, 1], 500)
    true_labels = np.random.choice([0, 1], 500)

    sensitive_features = pd.DataFrame(
        {
            "gender": np.random.choice(["Male", "Female"], 500),
            "age_group": np.random.choice(["Young", "Old"], 500),
        }
    )

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    results = analyzer.analyze()

    # Should have results for both attributes
    assert "gender" in results
    assert "age_group" in results


def test_generate_report_classification(classification_bias_data):
    """Test report generation for classification."""
    predictions, true_labels, sensitive_features = classification_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    report = analyzer.generate_report()

    # Check that report contains key sections
    assert "Bias and Fairness Analysis Report" in report
    assert "Classification" in report  # Task type
    assert "Analysis: group" in report
    assert "Performance by Group" in report
    assert "Fairness Metrics" in report
    assert "Recommendations" in report


def test_generate_report_regression(regression_bias_data):
    """Test report generation for regression."""
    predictions, true_labels, sensitive_features = regression_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="regression",
    )

    report = analyzer.generate_report()

    assert "Bias and Fairness Analysis Report" in report
    assert "Regression" in report  # Task type
    assert "MAE" in report  # Should have regression metrics


def test_save_report(classification_bias_data, tmp_path):
    """Test saving bias report to file."""
    predictions, true_labels, sensitive_features = classification_bias_data

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    analyzer.analyze()

    output_path = tmp_path / "bias_report.md"
    saved_path = analyzer.save_report(output_path)

    assert saved_path.exists()
    assert saved_path == output_path

    # Read and verify content
    with open(saved_path, "r") as f:
        content = f.read()
        assert "Bias and Fairness Analysis Report" in content


def test_perfect_fairness():
    """Test with perfectly fair predictions."""
    np.random.seed(42)

    # Create perfectly fair predictions (same for both groups)
    predictions = np.random.choice([0, 1], 500)
    true_labels = predictions.copy()  # Perfect predictions

    sensitive_features = pd.DataFrame(
        {
            "group": np.random.choice(["A", "B"], 500),
        }
    )

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    results = analyzer.analyze()
    fairness = results["group"]["fairness_metrics"]

    # Should have high fairness score
    assert fairness["overall_fairness_score"] >= 90


def test_single_group():
    """Test with single group (edge case)."""
    predictions = np.array([0, 1, 0, 1])
    true_labels = np.array([0, 1, 0, 1])
    sensitive_features = pd.DataFrame({"group": ["A", "A", "A", "A"]})

    analyzer = BiasAnalyzer(
        predictions=predictions,
        true_labels=true_labels,
        sensitive_features=sensitive_features,
        task_type="classification",
    )

    results = analyzer.analyze()

    # Should still work with single group
    assert "group" in results
    assert len(results["group"]["group_metrics"]) == 1


def test_zero_tpr_group_reports_significant_fairness_concerns():
    """A group with zero TPR/PPV must yield 0.0 ratios and not inflate overall score."""
    y = np.array([1] * 5 + [0] * 5 + [1] * 5 + [0] * 5)
    p = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0] + [0] * 5 + [1, 0, 0, 0, 0])
    res = BiasAnalyzer(p, y, pd.DataFrame({"grp": ["A"] * 10 + ["B"] * 10})).analyze()["grp"]

    fairness = res["fairness_metrics"]
    assert fairness["demographic_parity_ratio"] == pytest.approx(0.2)
    assert fairness["equal_opportunity_ratio"] == 0.0
    assert fairness["predictive_parity_ratio"] == 0.0
    assert fairness["overall_fairness_score"] == pytest.approx((0.2 + 0.0 + 0.0) / 3 * 100)
    assert "Significant fairness concerns" in res["summary"]
    assert "equal opportunity violation" in res["summary"]


def test_regression_overall_score_uses_only_regression_ratios():
    """Regression fairness score averages only mae_ratio and rmse_ratio."""
    analyzer = BiasAnalyzer(
        predictions=np.array([1.0, 2.0, 1.0, 2.0]),
        true_labels=np.array([1.0, 2.0, 1.0, 2.0]),
        sensitive_features=pd.DataFrame({"grp": ["A", "A", "B", "B"]}),
        task_type="regression",
    )
    score = analyzer._calculate_overall_fairness_score({"mae_ratio": 0.5, "rmse_ratio": 0.5})
    assert score == pytest.approx(50.0)


def test_holdout_report_filters_before_comparing_and_handles_absent_classes():
    # The omitted group has the highest selection rate. It must not set the denominator.
    groups = pd.DataFrame({"region": ["a"] * 4 + ["b"] * 4 + ["hidden"] * 3 + [None]})
    truth = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0])
    pred = np.array([1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1])
    report = BiasAnalyzer(pred, truth, groups).holdout_report(min_group_size=4)
    assert "hidden" not in report
    assert "| a | 4 | 0.2500 | 0.5000 | 0.0000 |" in report
    assert "| b | 4 | 0.7500 | 1.0000 | 0.5000 |" in report
    assert "Selection-rate ratio: 0.3333" in report
    assert "TPR gap: 0.5000" in report and "FPR gap: 0.5000" in report

    truth[4:8] = 0
    report = BiasAnalyzer(pred, truth, groups).holdout_report(min_group_size=4)
    assert "| b | 4 | 0.7500 | N/A | 0.7500 |" in report
    assert "TPR gap: N/A" in report
    assert "FPR gap: 0.7500" in report


def test_holdout_report_suppresses_comparison_group_and_undefined_ratios():
    groups = pd.DataFrame({"attribute": ["large"] * 5 + ["tiny"] * 4})
    zeros = np.zeros(9, dtype=int)
    analyzer = BiasAnalyzer(zeros, zeros, groups)
    report = analyzer.holdout_report(min_group_size=5)
    assert "| large | 5 |" in report and "tiny" not in report
    assert "Selection-rate ratio: N/A" in report
    assert "FPR gap: N/A" in report
    assert "Selection-rate ratio: N/A" in analyzer.holdout_report(min_group_size=4)
    assert "| large |" not in analyzer.holdout_report(min_group_size=6)


def test_undefined_tpr_and_ppv_groups_treated_as_none():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])
    res = BiasAnalyzer(y.copy(), y, pd.DataFrame({"g": list("AAAABBBB")})).analyze()["g"]
    assert res["group_metrics"]["B"]["true_positive_rate"] is None
    assert res["group_metrics"]["B"]["positive_predictive_value"] is None
    assert "equal_opportunity_ratio" not in res["fairness_metrics"]
    assert "predictive_parity_ratio" not in res["fairness_metrics"]
    assert "equal opportunity" not in res["summary"]
