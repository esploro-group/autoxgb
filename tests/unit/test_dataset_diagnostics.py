"""Unit tests for DatasetDiagnostics."""

import json

import numpy as np
import pandas as pd
import pytest

from autoxgb.reporting.dataset_diagnostics import DatasetDiagnostics


@pytest.fixture
def sample_data():
    """Create sample dataset for testing."""
    np.random.seed(42)

    df = pd.DataFrame(
        {
            "numerical_1": np.random.randn(1000),
            "numerical_2": np.random.randn(1000) * 10 + 50,
            "categorical_1": np.random.choice(["A", "B", "C"], 1000),
            "categorical_2": np.random.choice([f"cat_{i}" for i in range(100)], 1000),
            "target": np.random.choice([0, 1], 1000),
        }
    )

    # Introduce some missing values
    df.loc[df.index[:50], "numerical_1"] = np.nan
    df.loc[df.index[:20], "categorical_1"] = np.nan

    # Introduce some duplicates
    df = pd.concat([df, df.iloc[:10]], ignore_index=True)

    return df


def test_dataset_diagnostics_initialization(sample_data):
    """Test diagnostics initialization."""
    diagnostics = DatasetDiagnostics(sample_data)

    assert diagnostics.data is not None
    assert len(diagnostics.data) == len(sample_data)
    assert diagnostics.target_column is None


def test_dataset_diagnostics_with_target(sample_data):
    """Test diagnostics with target column."""
    diagnostics = DatasetDiagnostics(sample_data, target_column="target")

    assert diagnostics.target_column == "target"


def test_analyze_basic_info(sample_data):
    """Test basic information analysis."""
    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    basic_info = diagnostics.analysis_results["basic_info"]

    assert basic_info["n_rows"] == len(sample_data)
    assert basic_info["n_columns"] == len(sample_data.columns)
    assert basic_info["duplicates"] > 0  # We added duplicates
    assert basic_info["memory_usage_mb"] > 0


def test_analyze_missing_values(sample_data):
    """Test missing values analysis."""
    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    missing = diagnostics.analysis_results["missing_values"]

    assert missing["total_missing"] > 0  # We added missing values
    assert missing["columns_with_missing"] >= 2  # At least 2 columns with missing
    assert len(missing["missing_by_column"]) >= 2


def test_analyze_data_types(sample_data):
    """Test data types analysis."""
    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    types = diagnostics.analysis_results["data_types"]

    assert types["n_numerical"] >= 3  # numerical_1, numerical_2, target
    assert types["n_categorical"] >= 2  # categorical_1, categorical_2
    assert "numerical_columns" in types
    assert "categorical_columns" in types


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_datetime_detection(tz):
    df = pd.DataFrame({"Login": pd.date_range("2024-01-01", periods=3, tz=tz)})
    diagnostics = DatasetDiagnostics(df)
    report = diagnostics.analyze()
    assert report["data_types"]["n_datetime"] == 1


def test_analyze_numerical_features(sample_data):
    """Test numerical features analysis."""
    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    num_stats = diagnostics.analysis_results["numerical_stats"]

    assert "features" in num_stats
    assert len(num_stats["features"]) > 0

    # Check first feature stats
    feature = num_stats["features"][0]
    assert "column" in feature
    assert "mean" in feature
    assert "median" in feature
    assert "std" in feature
    assert "min" in feature
    assert "max" in feature
    assert "skewness" in feature
    assert "kurtosis" in feature


def test_constant_numeric_column_has_no_normality_result():
    diagnostics = DatasetDiagnostics(pd.DataFrame({"flag": [1.0] * 20, "x": range(20)}))
    diagnostics.analyze()
    features = {
        item["column"]: item for item in diagnostics.analysis_results["numerical_stats"]["features"]
    }

    assert features["flag"]["is_normal"] is None
    assert features["flag"]["normality_p_value"] is None
    assert isinstance(features["x"]["normality_p_value"], float)
    assert "p=nan" not in diagnostics.generate_report()


def test_analyze_categorical_features(sample_data):
    """Test categorical features analysis."""
    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    cat_stats = diagnostics.analysis_results["categorical_stats"]

    assert "features" in cat_stats
    assert len(cat_stats["features"]) > 0

    # Check first feature stats
    feature = cat_stats["features"][0]
    assert "column" in feature
    assert "n_unique" in feature
    assert "most_frequent" in feature
    assert "cardinality" in feature


def test_detect_outliers(sample_data):
    """Test outlier detection."""
    # Add some outliers
    sample_data.loc[0, "numerical_1"] = 1000  # Clear outlier

    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    outliers = diagnostics.analysis_results["outliers"]

    assert "features" in outliers
    assert len(outliers["features"]) > 0

    # Check outlier info
    feature = outliers["features"][0]
    assert "column" in feature
    assert "outliers_iqr" in feature
    assert "outliers_zscore" in feature
    assert "iqr_lower_bound" in feature
    assert "iqr_upper_bound" in feature


def test_analyze_correlations(sample_data):
    """Test correlation analysis."""
    diagnostics = DatasetDiagnostics(sample_data, target_column="target")
    diagnostics.analyze()

    corr = diagnostics.analysis_results["correlations"]

    # Should have correlation info
    assert "high_correlations" in corr or "target_correlations" in corr


def test_calculate_data_quality_score(sample_data):
    """Test data quality score calculation."""
    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    quality = diagnostics.analysis_results["data_quality_score"]

    assert "overall" in quality
    assert "completeness" in quality
    assert "uniqueness" in quality
    assert "consistency" in quality
    assert "rating" in quality

    # Scores should be between 0 and 100
    assert 0 <= quality["overall"] <= 100
    assert 0 <= quality["completeness"] <= 100
    assert 0 <= quality["uniqueness"] <= 100
    assert 0 <= quality["consistency"] <= 100

    # Rating should be a valid string
    assert quality["rating"] in ["Excellent", "Good", "Fair", "Poor"]


def test_generate_report(sample_data):
    """Test report generation."""
    diagnostics = DatasetDiagnostics(sample_data)
    report = diagnostics.generate_report()

    # Check that report contains key sections
    assert "Dataset Diagnostics Report" in report
    assert "Basic Information" in report
    assert "Data Quality Score" in report
    assert "Missing Values" in report
    assert "Data Types" in report


def test_save_report(sample_data, tmp_path):
    """Test saving report to file."""
    diagnostics = DatasetDiagnostics(sample_data)
    diagnostics.analyze()

    output_path = tmp_path / "diagnostics_report.txt"
    saved_path = diagnostics.save_report(output_path)

    assert saved_path.exists()
    assert saved_path == output_path

    # Read and verify content
    with open(saved_path, "r") as f:
        content = f.read()
        assert "Dataset Diagnostics Report" in content


@pytest.mark.parametrize(
    "data",
    [pd.DataFrame(columns=["a", "b"]), pd.DataFrame(index=[0, 1]), pd.DataFrame()],
    ids=["no-rows", "no-columns", "neither"],
)
def test_empty_dataframe(data):
    with pytest.raises(
        ValueError, match="DatasetDiagnostics requires at least one row and one column"
    ):
        DatasetDiagnostics(data)


def test_single_column_dataframe():
    """Test with single column DataFrame."""
    df = pd.DataFrame({"single_col": range(100)})
    diagnostics = DatasetDiagnostics(df)
    results = diagnostics.analyze()

    assert results["basic_info"]["n_rows"] == 100
    assert results["basic_info"]["n_columns"] == 1


def test_perfect_quality_data():
    """Test with perfect quality data (no missing, no duplicates)."""
    df = pd.DataFrame(
        {
            "col1": range(100),
            "col2": range(100, 200),
        }
    )

    diagnostics = DatasetDiagnostics(df)
    results = diagnostics.analyze()

    quality = results["data_quality_score"]

    # Should have high scores
    assert quality["completeness"] == 100.0  # No missing values
    assert quality["uniqueness"] == 100.0  # No duplicates


def test_target_correlation_keeps_negative_sign():
    x = np.arange(20.0)
    df = pd.DataFrame({"x": x, "y": -2 * x + 1})

    results = DatasetDiagnostics(df, target_column="y").analyze()
    target_corr = results["correlations"]["target_correlations"]

    assert target_corr[0]["feature"] == "x"
    assert target_corr[0]["correlation"] == pytest.approx(-1.0)


def test_target_correlations_ranked_by_magnitude():
    rng = np.random.default_rng(0)
    x = np.arange(100.0)
    df = pd.DataFrame(
        {
            "strong_negative": -x,
            "weak_positive": x + rng.normal(0, 60, 100),
            "y": x,
        }
    )

    results = DatasetDiagnostics(df, target_column="y").analyze()
    target_corr = results["correlations"]["target_correlations"]

    assert target_corr[0]["feature"] == "strong_negative"
    assert target_corr[0]["correlation"] < 0
    assert target_corr[1]["feature"] == "weak_positive"
    assert target_corr[1]["correlation"] > 0


def test_analyze_result_is_json_serializable_with_duplicates():
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, 2.0, 3.0],
            "cat": ["a", "b", "b", "c"],
        }
    )

    result = DatasetDiagnostics(df).analyze()

    assert type(result["basic_info"]["duplicates"]) is int
    assert result["basic_info"]["duplicates"] == 1
    assert type(result["basic_info"]["duplicate_percentage"]) is float
    assert result["basic_info"]["duplicate_percentage"] == pytest.approx(25.0)
    json.dumps(result)


def test_analyze_result_is_json_serializable_with_normality_test():
    # 9+ values run the Shapiro-Wilk test, which used to store a numpy bool.
    df = pd.DataFrame({"x": [1.0, 2.5, 3.1, 4.7, 5.2, 6.8, 7.3, 8.9, 9.4, 10.0]})

    result = DatasetDiagnostics(df).analyze()

    feature = result["numerical_stats"]["features"][0]
    assert type(feature["is_normal"]) is bool
    json.dumps(result)
