"""Unit tests for DriftDetector."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from autoxgb.mlops.drift_detector import DriftDetector


@pytest.fixture
def sample_data():
    """Create sample dataset for testing."""
    np.random.seed(42)

    df = pd.DataFrame(
        {
            "numerical_1": np.random.randn(1000),
            "numerical_2": np.random.randn(1000) * 10 + 50,
            "categorical_1": np.random.choice(["A", "B", "C"], 1000),
            "categorical_2": np.random.choice([f"cat_{i}" for i in range(10)], 1000),
        }
    )

    return df


def test_drift_detector_initialization(sample_data):
    """Test drift detector initialization."""
    detector = DriftDetector(baseline_data=sample_data)

    assert detector.baseline_data is not None
    assert len(detector.numerical_cols) == 2
    assert len(detector.categorical_cols) == 2
    assert detector.significance_level == 0.05


def test_no_drift_detection(sample_data):
    """Test when there is no drift (same distribution)."""
    detector = DriftDetector(baseline_data=sample_data)

    # Use same data - should detect no drift
    result = detector.detect_drift(new_data=sample_data)

    assert not result["overall_drift"]
    assert result["drift_score"] < 0.2  # Less than 20% threshold
    assert len(result["drifted_features"]) == 0


def test_numerical_drift_detection(sample_data):
    """Test detection of drift in numerical features."""
    detector = DriftDetector(baseline_data=sample_data, numerical_method="ks")

    # Create drifted data (shift mean)
    drifted_data = sample_data.copy()
    drifted_data["numerical_1"] = drifted_data["numerical_1"] + 5  # Significant shift

    result = detector.detect_drift(new_data=drifted_data)

    assert "numerical_1" in result["drifted_features"]
    assert result["feature_drift"]["numerical_1"]["drift_detected"]
    assert isinstance(result["feature_drift"]["numerical_1"]["p_value"], float)


def test_categorical_drift_detection(sample_data):
    """Test detection of drift in categorical features."""
    detector = DriftDetector(baseline_data=sample_data, categorical_method="chi2")

    # Create drifted data (change distribution)
    drifted_data = sample_data.copy()
    # Change most values to "A"
    drifted_data["categorical_1"] = "A"

    result = detector.detect_drift(new_data=drifted_data)

    assert "categorical_1" in result["drifted_features"]
    assert result["feature_drift"]["categorical_1"]["drift_detected"]


def _categorical_frame(counts):
    """Build a single categorical column with exact value counts."""
    return pd.DataFrame(
        {"category": [value for value, count in counts.items() for _ in range(count)]}
    )


def _assert_chi2_matches_reference(feature, observed, expected):
    """Check detector chi-square output against scipy and a manual Pearson sum."""
    statistic, p_value, _, scipy_expected = stats.chi2_contingency(observed, correction=False)
    np.testing.assert_allclose(scipy_expected, expected)
    pearson = ((observed - expected) ** 2 / expected).sum()
    np.testing.assert_allclose(feature["statistic"], statistic)
    np.testing.assert_allclose(feature["statistic"], pearson)
    np.testing.assert_allclose(feature["p_value"], p_value)


def test_categorical_chi2_drift_deterministic():
    """Chi-square flags a deterministic categorical shift."""
    baseline = _categorical_frame({"A": 600, "B": 300, "C": 100})
    shifted = _categorical_frame({"A": 50, "B": 150, "C": 300})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=shifted)

    feature = result["feature_drift"]["category"]
    observed = np.array([[600, 300, 100], [50, 150, 300]])
    expected = np.array([[1300 / 3, 300.0, 800 / 3], [650 / 3, 150.0, 400 / 3]])
    _assert_chi2_matches_reference(feature, observed, expected)
    assert feature["drift_detected"]
    assert feature["p_value"] < 0.05


def test_categorical_chi2_no_drift_identical_proportions():
    """Identical categorical proportions produce no drift and a finite p-value."""
    baseline = _categorical_frame({"A": 600, "B": 300, "C": 100})
    new = _categorical_frame({"A": 300, "B": 150, "C": 50})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=new)

    feature = result["feature_drift"]["category"]
    observed = np.array([[600, 300, 100], [300, 150, 50]])
    expected = np.array([[600.0, 300.0, 100.0], [300.0, 150.0, 50.0]])
    _assert_chi2_matches_reference(feature, observed, expected)
    assert not feature["drift_detected"]
    assert np.isfinite(feature["p_value"])
    assert feature["p_value"] >= detector.significance_level


def test_categorical_chi2_single_category_unequal_sizes():
    """A single identical category across unequal sizes reports no drift."""
    baseline = _categorical_frame({"A": 300})
    new = _categorical_frame({"A": 100})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=new)

    feature = result["feature_drift"]["category"]
    assert not feature["drift_detected"]
    assert feature["p_value"] == 1.0
    assert feature["statistic"] == 0.0


def test_categorical_chi2_unseen_category():
    """An unseen category is handled and flagged as drift."""
    baseline = _categorical_frame({"A": 600, "B": 300, "C": 100})
    new = _categorical_frame({"A": 600, "B": 300, "C": 100, "D": 100})

    detector = DriftDetector(baseline_data=baseline, categorical_method="chi2")
    result = detector.detect_drift(new_data=new)

    feature = result["feature_drift"]["category"]
    assert feature["drift_detected"]
    assert np.isfinite(feature["p_value"])
    assert feature["p_value"] < 0.05


def test_wasserstein_method(sample_data):
    """Test Wasserstein distance method for numerical drift."""
    detector = DriftDetector(baseline_data=sample_data, numerical_method="wasserstein")

    # Create drifted data
    drifted_data = sample_data.copy()
    drifted_data["numerical_1"] = drifted_data["numerical_1"] * 2  # Scale change

    result = detector.detect_drift(new_data=drifted_data)

    assert "numerical_1" in result["feature_drift"]
    feature = result["feature_drift"]["numerical_1"]
    assert feature["method"] == "wasserstein"
    assert feature["drift_detected"] is True
    assert feature["p_value"] is None
    assert isinstance(feature["statistic"], float)
    assert feature["statistic"] == pytest.approx(
        stats.wasserstein_distance(sample_data["numerical_1"], drifted_data["numerical_1"])
    )
    report = detector.generate_report()
    assert "P-value" not in report
    assert "Statistic:" in report
    unchanged = detector.detect_drift(new_data=sample_data)["feature_drift"]["numerical_1"]
    assert unchanged["drift_detected"] is False
    assert unchanged["p_value"] is None


def test_psi_method(sample_data):
    """Test PSI method for categorical drift."""
    detector = DriftDetector(baseline_data=sample_data, categorical_method="psi")

    # Create drifted data
    drifted_data = sample_data.copy()
    drifted_data["categorical_1"] = np.random.choice(["A", "B"], 1000, p=[0.9, 0.1])

    result = detector.detect_drift(new_data=drifted_data)

    assert "categorical_1" in result["feature_drift"]
    assert result["feature_drift"]["categorical_1"]["method"] == "psi"


def test_psi_matches_worked_example():
    """PSI matches the hand-computed example from issue #29."""
    baseline = _categorical_frame({"A": 500, "B": 300, "C": 200})
    new = _categorical_frame({"A": 300, "B": 300, "C": 400})

    detector = DriftDetector(baseline_data=baseline, categorical_method="psi")
    feature = detector.detect_drift(new_data=new)["feature_drift"]["category"]

    # Sum of (new - baseline) * ln(new / baseline) over the three buckets.
    assert feature["statistic"] == pytest.approx(0.2408, abs=5e-5)
    assert feature["drift_detected"]


def test_psi_near_identical_distributions_reports_no_drift():
    """Small share changes stay below the PSI alert threshold."""
    baseline = _categorical_frame({"A": 500, "B": 300, "C": 200})
    new = _categorical_frame({"A": 505, "B": 295, "C": 200})

    detector = DriftDetector(baseline_data=baseline, categorical_method="psi")
    feature = detector.detect_drift(new_data=new)["feature_drift"]["category"]

    assert feature["statistic"] < 0.01
    assert not feature["drift_detected"]


def test_prediction_drift_detection(sample_data):
    """Test prediction drift detection."""
    baseline_predictions = np.random.choice([0, 1], 1000, p=[0.5, 0.5])
    detector = DriftDetector(baseline_data=sample_data, baseline_predictions=baseline_predictions)

    # Create drifted predictions (different distribution)
    new_predictions = np.random.choice([0, 1], 1000, p=[0.8, 0.2])

    result = detector.detect_drift(new_data=sample_data, new_predictions=new_predictions)

    assert result["prediction_drift"] is not None
    assert result["prediction_drift"]["drift_detected"]


@pytest.mark.parametrize("missing_in", ["baseline", "new"])
def test_prediction_drift_ignores_nan_in_either_sample(missing_in):
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=200)})
    baseline = rng.normal(size=200)
    new = rng.normal(loc=5, size=200)
    if missing_in == "baseline":
        baseline[0] = np.nan
    else:
        new[0] = np.nan
    detector = DriftDetector(data, baseline_predictions=baseline)

    prediction = detector.detect_drift(data, new_predictions=new)["prediction_drift"]

    expected = stats.ks_2samp(baseline[~np.isnan(baseline)], new[~np.isnan(new)])
    assert prediction["method"] == "ks"
    assert prediction["drift_detected"] is True
    assert np.isfinite(prediction["p_value"])
    assert prediction["p_value"] == expected.pvalue
    assert prediction["statistic"] == expected.statistic
    assert prediction["missing_rate_baseline"] == (1 / 200 if missing_in == "baseline" else 0)
    assert prediction["missing_rate_new"] == (1 / 200 if missing_in == "new" else 0)


def test_missing_prediction_is_not_a_twenty_first_class():
    classes = np.tile(np.arange(20), 10)
    detector = DriftDetector(pd.DataFrame(), baseline_predictions=np.append(classes, np.nan))

    prediction = detector.detect_drift(pd.DataFrame(), new_predictions=classes)["prediction_drift"]

    assert prediction["method"] == "chi2"
    assert not prediction["drift_detected"]
    assert prediction["p_value"] == 1.0
    assert prediction["missing_rate_baseline"] == 1 / 201
    assert prediction["missing_rate_new"] == 0


@pytest.mark.parametrize(
    "baseline, method",
    [(np.linspace(0, 1, 100), "ks"), (np.array([0.0, 1.0, np.nan]), "chi2")],
)
def test_all_new_predictions_missing_signals_drift(baseline, method):
    data = pd.DataFrame({"amount": np.arange(len(baseline))})
    detector = DriftDetector(data, baseline_predictions=baseline)

    result = detector.detect_drift(data, new_predictions=np.full(len(baseline), np.nan))

    prediction = result["prediction_drift"]
    assert prediction["drift_detected"] is True
    assert prediction["p_value"] is None
    assert prediction["statistic"] is None
    assert prediction["method"] == method
    assert prediction["missing_rate_new"] == 1.0


@pytest.mark.parametrize("baseline, new", [([1.0], []), ([np.nan], [np.nan])])
def test_no_prediction_drift_without_rows_or_usable_baseline(baseline, new):
    detector = DriftDetector(pd.DataFrame(), baseline_predictions=np.array(baseline))

    result = detector.detect_drift(pd.DataFrame(), new_predictions=np.array(new))

    assert result["prediction_drift"]["drift_detected"] is False


def test_empty_and_all_missing_predictions_have_distinct_missing_rates():
    detector = DriftDetector(pd.DataFrame(), baseline_predictions=np.array([]))
    prediction = detector.detect_drift(pd.DataFrame(), new_predictions=np.array([np.nan]))[
        "prediction_drift"
    ]

    assert prediction["missing_rate_baseline"] is None
    assert prediction["missing_rate_new"] == 1.0


def test_prediction_drift_reports_psi_for_class_predictions(sample_data):
    """The reported method is the categorical method that actually ran."""
    rng = np.random.default_rng(7)
    baseline_predictions = rng.choice([0, 1], 1000, p=[0.5, 0.5])
    detector = DriftDetector(
        baseline_data=sample_data,
        baseline_predictions=baseline_predictions,
        categorical_method="psi",
    )

    new_predictions = rng.choice([0, 1], 1000, p=[0.8, 0.2])
    prediction = detector.detect_drift(new_data=sample_data, new_predictions=new_predictions)[
        "prediction_drift"
    ]

    assert prediction["method"] == "psi"
    assert prediction["p_value"] is None
    assert prediction["statistic"] >= 0


def test_prediction_drift_reports_wasserstein_for_continuous_predictions(sample_data):
    """The reported method is the numerical method that actually ran."""
    rng = np.random.default_rng(11)
    baseline_predictions = rng.normal(size=1000)
    detector = DriftDetector(
        baseline_data=sample_data,
        baseline_predictions=baseline_predictions,
        numerical_method="wasserstein",
    )

    new_predictions = rng.normal(loc=1.0, size=1000)
    prediction = detector.detect_drift(new_data=sample_data, new_predictions=new_predictions)[
        "prediction_drift"
    ]

    assert prediction["method"] == "wasserstein"
    assert prediction["drift_detected"] is True
    assert prediction["p_value"] is None
    assert isinstance(prediction["statistic"], float)
    assert prediction["statistic"] >= 0
    section = detector.generate_report().split("### Prediction Drift", 1)[1]
    assert "P-value" not in section
    assert "Statistic:" in section


def test_drift_history(sample_data):
    """Test drift history tracking."""
    detector = DriftDetector(baseline_data=sample_data)

    # Run multiple drift checks
    detector.detect_drift(new_data=sample_data)
    detector.detect_drift(new_data=sample_data)

    assert len(detector.drift_history) == 2


def test_drift_summary(sample_data):
    """Test drift summary generation."""
    detector = DriftDetector(baseline_data=sample_data)

    detector.detect_drift(new_data=sample_data)
    summary = detector.get_drift_summary()

    assert isinstance(summary, pd.DataFrame)
    assert len(summary) == 1
    assert "drift_score" in summary.columns


def test_generate_report(sample_data):
    """Test drift report generation."""
    detector = DriftDetector(baseline_data=sample_data)

    detector.detect_drift(new_data=sample_data)
    report = detector.generate_report()

    assert "Drift Detection Report" in report
    assert "Overall Drift" in report


@pytest.fixture
def integer_feature_drift():
    values = np.arange(100)
    detector = DriftDetector(pd.DataFrame({0: values, 1: values, 2: values}))
    detector.detect_drift(pd.DataFrame({0: values + 100}))
    return detector


def test_drift_summary_with_integer_feature_names(integer_feature_drift):
    summary = integer_feature_drift.get_drift_summary()

    assert summary["drifted_features"].tolist() == ["0, 1, 2"]


def test_drift_report_with_integer_feature_names(integer_feature_drift):
    report = integer_feature_drift.generate_report()

    assert "- **0** (numerical)" in report
    assert "### Missing Features\n\n- 1, 2\n" in report


def test_save_report(sample_data, tmp_path):
    """Test saving drift report to file."""
    detector = DriftDetector(baseline_data=sample_data)

    detector.detect_drift(new_data=sample_data)

    output_path = tmp_path / "drift_report.md"
    saved_path = detector.save_report(output_path)

    assert saved_path.exists()
    assert saved_path == output_path


def test_missing_numerical_and_categorical_features_reported_as_drift():
    rng = np.random.default_rng(0)
    baseline = pd.DataFrame(
        {
            "a": rng.normal(0, 1, 100),
            "b": rng.normal(0, 1, 100),
            "c": rng.normal(0, 1, 100),
            "d": rng.normal(0, 1, 100),
            "e": rng.normal(0, 1, 100),
        }
    )
    detector = DriftDetector(baseline)

    # No missing features -> missing_features is empty
    clean = detector.detect_drift(baseline.copy())
    assert clean["missing_features"] == []

    # Drop two numerical features -> drift_score == 0.4, overall_drift == True
    partial = baseline[["a", "b", "c"]].copy()
    res = detector.detect_drift(partial)
    assert res["missing_features"] == ["d", "e"]
    assert "d" in res["drifted_features"]
    assert "e" in res["drifted_features"]
    assert res["drift_score"] == pytest.approx(0.4)
    assert res["overall_drift"] is True

    report = detector.generate_report(latest_only=True)
    assert "Missing Features" in report
    assert "d, e" in report

    # Missing categorical column is also reported
    cat_base = pd.DataFrame(
        {
            "num": rng.normal(0, 1, 100),
            "cat": rng.choice(["x", "y"], 100),
        }
    )
    cat_detector = DriftDetector(cat_base)
    cat_res = cat_detector.detect_drift(cat_base[["num"]].copy())
    assert cat_res["missing_features"] == ["cat"]
    assert "cat" in cat_res["drifted_features"]
    assert cat_res["drift_score"] == pytest.approx(0.5)
    assert cat_res["overall_drift"] is True


@pytest.mark.parametrize(
    ("baseline", "new", "feature_type"),
    [
        ([1.0, np.nan, 2.0, 2.0], [np.nan] * 4, "numerical"),
        (pd.Categorical(["a", None, "b", "b"]), pd.Categorical([None] * 4), "categorical"),
    ],
)
def test_new_all_missing_feature_is_drifted(baseline, new, feature_type):
    detector = DriftDetector(pd.DataFrame({"feature": baseline}))
    result = detector.detect_drift(pd.DataFrame({"feature": new}))

    assert result["empty_features"] == ["feature"]
    assert result["missing_features"] == []
    assert result["drifted_features"] == ["feature"]
    assert result["drift_score"] == 1.0
    assert result["overall_drift"]
    feature = result["feature_drift"]["feature"]
    assert feature["drift_detected"]
    assert feature["type"] == feature_type
    assert feature["p_value"] is None
    assert feature["statistic"] is None
    assert feature["missing_rate_baseline"] == 0.25
    assert feature["missing_rate_new"] == 1.0
    assert "### Empty Features" in detector.generate_report()


def test_missing_rates_are_reported_without_changing_distribution_tests():
    baseline = pd.DataFrame({"number": [1.0, 1.0, 1.0, np.nan], "category": ["A", "A", "A", None]})
    current = pd.DataFrame(
        {"number": [1.0, np.nan, np.nan, np.nan], "category": ["A", None, None, None]}
    )

    result = DriftDetector(baseline).detect_drift(current)

    assert not result["overall_drift"]
    assert result["empty_features"] == []
    for name in baseline.columns:
        feature = result["feature_drift"][name]
        assert not feature["drift_detected"]
        assert feature["p_value"] == 1.0
        assert feature["missing_rate_baseline"] == 0.25
        assert feature["missing_rate_new"] == 0.75


def test_all_missing_baseline_and_zero_row_batch_do_not_create_empty_feature_drift():
    baseline = pd.DataFrame({"always_missing": [np.nan, np.nan], "number": [1.0, 2.0]})
    detector = DriftDetector(baseline)

    result = detector.detect_drift(baseline)
    assert result["empty_features"] == []
    assert not result["overall_drift"]
    assert result["feature_drift"]["always_missing"]["missing_rate_baseline"] == 1.0
    assert result["feature_drift"]["always_missing"]["missing_rate_new"] == 1.0

    result = detector.detect_drift(baseline.iloc[:0])
    assert result["empty_features"] == []
    assert not result["overall_drift"]
    assert result["feature_drift"]["number"]["missing_rate_new"] is None


def test_numeric_psi_uses_frozen_bins_and_keeps_both_tails():
    from autoxgb.mlops.drift_detector import numeric_reference, population_stability

    ref = numeric_reference(np.arange(100.0))
    assert len(ref["cuts"]) == 9
    assert ref["shares"] == pytest.approx([0.1] * 10 + [0.0])
    # Only the first two deciles change, from (10%, 10%) to (5%, 15%).
    current = np.r_[np.arange(5.0), np.arange(10.0, 15.0), np.arange(10.0, 100.0)]
    current[0], current[-1] = -1e6, 1e6
    assert population_stability(ref, current) == pytest.approx(0.05 * np.log(3))
    assert population_stability(ref, np.arange(100.0)) == pytest.approx(0.0)


def test_discrete_psi_separates_unseen_values_and_missing():
    from autoxgb.mlops.drift_detector import numeric_reference, population_stability

    ref = numeric_reference(np.array([1.0, 1.0, 3.0, np.nan]))
    assert ref["values"] == [1.0, 3.0]
    assert ref["shares"] == [0.5, 0.25, 0, 0.25]
    assert population_stability(ref, np.array([3.0, 1.0, np.nan, 1.0])) == 0
    # Missing stays at 25%. A previously unseen value replaces the entire 3.0 bin.
    shifted = np.array([2.0, 1.0, np.nan, 1.0])
    assert population_stability(ref, shifted) == pytest.approx(
        2 * (0.25 - 1e-4) * np.log(0.25 / 1e-4)
    )
    assert population_stability(ref, np.array([3.0, 1.0, 1.0, 1.0])) > 0


@pytest.mark.parametrize("value", [np.nan, 1.0])
def test_constant_psi_reports_new_values(value):
    from autoxgb.mlops.drift_detector import numeric_reference, population_stability

    baseline = np.full(30, value)
    ref = numeric_reference(baseline)
    assert population_stability(ref, baseline) == 0.0
    assert 0 < population_stability(ref, np.full(10, 2.0)) < np.inf


@pytest.mark.parametrize("method", ["chi", "Chi2", "", "psi2"])
def test_invalid_categorical_method_is_rejected_at_construction(sample_data, method):
    with pytest.raises(ValueError, match="categorical_method"):
        DriftDetector(baseline_data=sample_data, categorical_method=method)


@pytest.mark.parametrize("method", ["wassertein", "KS", "", "ks2"])
def test_invalid_numerical_method_is_rejected_even_without_numerical_columns(method):
    baseline = pd.DataFrame({"category": ["a", "b"]})

    with pytest.raises(ValueError, match="numerical_method"):
        DriftDetector(baseline_data=baseline, numerical_method=method)


@pytest.mark.parametrize(
    "level",
    [0, -0.1, 1, 1.5, float("nan"), float("inf"), True, "0.05", None],
)
def test_invalid_significance_level_is_rejected(sample_data, level):
    with pytest.raises(ValueError, match="significance_level"):
        DriftDetector(baseline_data=sample_data, significance_level=level)


@pytest.mark.parametrize("categorical_method", ["chi2", "psi"])
@pytest.mark.parametrize("numerical_method", ["ks", "wasserstein"])
def test_every_valid_method_combination_constructs(
    sample_data, categorical_method, numerical_method
):
    detector = DriftDetector(
        baseline_data=sample_data,
        categorical_method=categorical_method,
        numerical_method=numerical_method,
        significance_level=0.01,
    )

    assert detector.categorical_method == categorical_method
    assert detector.numerical_method == numerical_method
    assert detector.significance_level == 0.01


@pytest.mark.parametrize("categorical_method", ["chi2", "psi"])
def test_boolean_column_that_flips_is_reported_as_drift(categorical_method):
    """A boolean flag is checked like a categorical column (#352)."""
    baseline = pd.DataFrame({"is_member": [False] * 100})
    detector = DriftDetector(baseline, categorical_method=categorical_method)

    assert "is_member" in detector.categorical_cols

    report = detector.detect_drift(pd.DataFrame({"is_member": [True] * 100}))
    assert report["drifted_features"] == ["is_member"]
    assert report["overall_drift"] is True


def test_boolean_column_without_change_reports_no_drift():
    baseline = pd.DataFrame({"is_member": [False] * 100})
    detector = DriftDetector(baseline)

    report = detector.detect_drift(pd.DataFrame({"is_member": [False] * 100}))
    assert report["drifted_features"] == []


@pytest.mark.parametrize("numerical_method", ["ks", "wasserstein"])
@pytest.mark.parametrize("categorical_method", ["chi2", "psi"])
@pytest.mark.parametrize("drifted", [False, True])
def test_feature_drift_flags_are_plain_python_bool_and_json_serializable(
    sample_data, numerical_method, categorical_method, drifted
):
    """Per-feature drift_detected flags must be plain bool so results serialize to JSON (#470)."""
    detector = DriftDetector(
        baseline_data=sample_data,
        numerical_method=numerical_method,
        categorical_method=categorical_method,
    )

    new_data = sample_data.copy()
    if drifted:
        new_data["numerical_1"] = new_data["numerical_1"] + 5
        new_data["categorical_1"] = "A"

    result = detector.detect_drift(new_data=new_data)

    for col, entry in result["feature_drift"].items():
        assert type(entry["drift_detected"]) is bool, col
    serialized = json.dumps(result["feature_drift"])
    assert json.loads(serialized) == result["feature_drift"]


@pytest.mark.parametrize(
    ("prediction_methods", "continuous", "method"),
    [
        ({"numerical_method": "ks"}, True, "ks"),
        ({"categorical_method": "psi"}, False, "psi"),
        ({"numerical_method": "wasserstein"}, True, "wasserstein"),
    ],
)
def test_prediction_drift_report_shows_method_and_score(
    sample_data, prediction_methods, continuous, method
):
    rng = np.random.default_rng(13)
    if continuous:
        baseline_predictions = rng.normal(size=500)
        new_predictions = rng.normal(loc=1.0, size=500)
    else:
        baseline_predictions = rng.choice([0, 1], 500, p=[0.5, 0.5])
        new_predictions = rng.choice([0, 1], 500, p=[0.8, 0.2])

    detector = DriftDetector(
        baseline_data=sample_data,
        baseline_predictions=baseline_predictions,
        **prediction_methods,
    )
    detector.detect_drift(new_data=sample_data, new_predictions=new_predictions)
    report = detector.generate_report()

    assert "### Prediction Drift" in report
    section = report.split("### Prediction Drift\n", 1)[1]
    assert f"- **Method:** {method}" in section
    assert "- **Statistic:**" in section
    assert "None" not in section
