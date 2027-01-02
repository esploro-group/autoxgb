"""Dataset diagnostics and data quality analysis.

This module provides comprehensive dataset analysis including:
- Data quality metrics
- Distribution analysis
- Missing value patterns
- Outlier detection
- Feature correlations
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union, cast

import numpy as np
import pandas as pd
from scipy import stats


class DatasetDiagnostics:
    """Analyze dataset quality and characteristics.

    Provides comprehensive diagnostics including:
    - Basic statistics (shape, types, missing values)
    - Distribution analysis (skewness, kurtosis)
    - Outlier detection (IQR method, z-score)
    - Correlation analysis
    - Data quality scoring

    Args:
        data: DataFrame to analyze
        target_column: Optional target column name

    Example:
        >>> diagnostics = DatasetDiagnostics(df, target_column="target")
        >>> report = diagnostics.analyze()
        >>> diagnostics.save_report("dataset_diagnostics.txt")
    """

    def __init__(
        self,
        data: pd.DataFrame,
        target_column: Optional[str] = None,
    ):
        if data.empty:
            raise ValueError("DatasetDiagnostics requires at least one row and one column")
        self.data = data.copy()
        self.target_column = target_column
        self.analysis_results: Dict[str, Any] = {}

    def analyze(self) -> Dict[str, Any]:
        """Run comprehensive dataset analysis.

        Returns:
            Dictionary containing all analysis results
        """
        self.analysis_results = {
            "basic_info": self._analyze_basic_info(),
            "missing_values": self._analyze_missing_values(),
            "data_types": self._analyze_data_types(),
            "numerical_stats": self._analyze_numerical_features(),
            "categorical_stats": self._analyze_categorical_features(),
            "outliers": self._detect_outliers(),
            "correlations": self._analyze_correlations(),
            "data_quality_score": self._calculate_data_quality_score(),
        }

        return self.analysis_results

    def _analyze_basic_info(self) -> Dict[str, Any]:
        """Analyze basic dataset information."""
        duplicates = int(self.data.duplicated().sum())
        return {
            "n_rows": len(self.data),
            "n_columns": len(self.data.columns),
            "memory_usage_mb": self.data.memory_usage(deep=True).sum() / 1024**2,
            "duplicates": duplicates,
            "duplicate_percentage": float((duplicates / len(self.data)) * 100),
        }

    def _analyze_missing_values(self) -> Dict[str, Any]:
        """Analyze missing value patterns."""
        missing_counts = self.data.isnull().sum()
        missing_percentages = (missing_counts / len(self.data)) * 100

        missing_info = []
        for col in self.data.columns:
            if missing_counts[col] > 0:
                missing_info.append(
                    {
                        "column": col,
                        "missing_count": int(missing_counts[col]),
                        "missing_percentage": float(missing_percentages[col]),
                    }
                )

        return {
            "total_missing": int(self.data.isnull().sum().sum()),
            "columns_with_missing": len([c for c in missing_counts.index if missing_counts[c] > 0]),
            "missing_by_column": missing_info,
            "overall_missing_percentage": float(
                (self.data.isnull().sum().sum() / self.data.size) * 100
            ),
        }

    def _analyze_data_types(self) -> Dict[str, Any]:
        """Analyze data types distribution."""
        type_counts = self.data.dtypes.value_counts()

        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.data.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()
        datetime_cols = self.data.select_dtypes(
            include=["datetime64", "datetimetz"]
        ).columns.tolist()

        return {
            "type_distribution": {str(k): int(v) for k, v in type_counts.items()},
            "numerical_columns": numerical_cols,
            "categorical_columns": categorical_cols,
            "datetime_columns": datetime_cols,
            "n_numerical": len(numerical_cols),
            "n_categorical": len(categorical_cols),
            "n_datetime": len(datetime_cols),
        }

    def _analyze_numerical_features(self) -> Dict[str, Any]:
        """Analyze numerical feature distributions."""
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns

        if len(numerical_cols) == 0:
            return {}

        stats_list = []
        for col in numerical_cols:
            series = self.data[col].dropna()

            if len(series) == 0:
                continue

            col_stats = {
                "column": col,
                "mean": float(series.mean()),
                "median": float(series.median()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "q25": float(series.quantile(0.25)),
                "q75": float(series.quantile(0.75)),
                "skewness": float(series.skew()),  # type: ignore[arg-type]  # pandas-stubs: skew() is a broad Scalar
                "kurtosis": float(series.kurtosis()),  # type: ignore[arg-type]  # pandas-stubs: kurtosis() is a broad Scalar
                "zeros": int((series == 0).sum()),
                "zeros_percentage": float(((series == 0).sum() / len(series)) * 100),
            }

            # Distribution test (normality)
            if len(series) > 8:  # Shapiro-Wilk requires at least 8 samples
                if series.nunique() == 1:
                    col_stats["normality_p_value"] = None
                    col_stats["is_normal"] = None
                else:
                    try:
                        _, p_value = stats.shapiro(series[:5000])  # Limit to 5000 samples
                        if np.isnan(p_value):
                            col_stats["normality_p_value"] = None
                            col_stats["is_normal"] = None
                        else:
                            col_stats["normality_p_value"] = float(p_value)
                            col_stats["is_normal"] = bool(p_value > 0.05)
                    except Exception:
                        col_stats["normality_p_value"] = None
                        col_stats["is_normal"] = None

            stats_list.append(col_stats)

        return {"features": stats_list}

    def _analyze_categorical_features(self) -> Dict[str, Any]:
        """Analyze categorical feature distributions."""
        categorical_cols = self.data.select_dtypes(include=["object", "category", "string"]).columns

        if len(categorical_cols) == 0:
            return {}

        stats_list = []
        for col in categorical_cols:
            series = self.data[col].dropna()

            if len(series) == 0:
                continue

            value_counts = series.value_counts()

            col_stats = {
                "column": col,
                "n_unique": int(series.nunique()),
                "most_frequent": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "most_frequent_count": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                "most_frequent_percentage": (
                    float((value_counts.iloc[0] / len(series)) * 100)
                    if len(value_counts) > 0
                    else 0.0
                ),
                "cardinality": (
                    "low"
                    if series.nunique() <= 10
                    else ("medium" if series.nunique() <= 50 else "high")
                ),
            }

            stats_list.append(col_stats)

        return {"features": stats_list}

    def _detect_outliers(self) -> Dict[str, Any]:
        """Detect outliers in numerical features using IQR method."""
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns

        if len(numerical_cols) == 0:
            return {}

        outlier_info = []
        for col in numerical_cols:
            series = self.data[col].dropna()

            if len(series) == 0:
                continue

            # IQR method
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers_iqr = ((series < lower_bound) | (series > upper_bound)).sum()

            # Z-score method
            z_scores = np.abs(stats.zscore(series))
            outliers_zscore = (z_scores > 3).sum()

            outlier_info.append(
                {
                    "column": col,
                    "outliers_iqr": int(outliers_iqr),
                    "outliers_iqr_percentage": float((outliers_iqr / len(series)) * 100),
                    "outliers_zscore": int(outliers_zscore),
                    "outliers_zscore_percentage": float((outliers_zscore / len(series)) * 100),
                    "iqr_lower_bound": float(lower_bound),
                    "iqr_upper_bound": float(upper_bound),
                }
            )

        return {"features": outlier_info}

    def _analyze_correlations(self) -> Dict[str, Any]:
        """Analyze feature correlations."""
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns

        if len(numerical_cols) < 2:
            return {}

        corr_matrix = self.data[numerical_cols].corr()

        # Find high correlations (excluding diagonal)
        high_corr: List[Dict[str, Any]] = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                corr_value = cast(float, corr_matrix.iloc[i, j])
                if abs(corr_value) > 0.7:  # Threshold for high correlation
                    high_corr.append(
                        {
                            "feature_1": corr_matrix.columns[i],
                            "feature_2": corr_matrix.columns[j],
                            "correlation": float(corr_value),
                        }
                    )

        # Sort by absolute correlation
        high_corr = sorted(high_corr, key=lambda x: abs(x["correlation"]), reverse=True)

        result = {
            "high_correlations": high_corr,
            "n_high_correlations": len(high_corr),
        }

        # Correlation with target if specified
        if self.target_column and self.target_column in numerical_cols:
            target_corr = (
                corr_matrix[self.target_column]
                .drop(self.target_column)
                .sort_values(key=abs, ascending=False)
            )
            result["target_correlations"] = [
                {"feature": str(feat), "correlation": float(corr)}
                for feat, corr in target_corr.head(10).items()
            ]

        return result

    def _calculate_data_quality_score(self) -> Dict[str, Any]:
        """Calculate overall data quality score (0-100)."""
        scores: Dict[str, Any] = {}

        # Completeness score (based on missing values)
        missing_pct = (self.data.isnull().sum().sum() / self.data.size) * 100
        completeness = max(0, 100 - missing_pct)
        scores["completeness"] = float(completeness)

        # Uniqueness score (based on duplicates)
        duplicate_pct = (self.data.duplicated().sum() / len(self.data)) * 100
        uniqueness = max(0, 100 - duplicate_pct)
        scores["uniqueness"] = float(uniqueness)

        # Consistency score (based on data types and outliers)
        # Simple heuristic: check if numerical columns have reasonable outlier rates
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        consistency: Union[float, np.floating]
        if len(numerical_cols) > 0:
            outlier_rates = []
            for col in numerical_cols:
                series = self.data[col].dropna()
                if len(series) > 0:
                    Q1 = series.quantile(0.25)
                    Q3 = series.quantile(0.75)
                    IQR = Q3 - Q1
                    outliers = ((series < (Q1 - 1.5 * IQR)) | (series > (Q3 + 1.5 * IQR))).sum()
                    outlier_rates.append(outliers / len(series))

            avg_outlier_rate = np.mean(outlier_rates) if outlier_rates else 0
            consistency = max(0, 100 - (avg_outlier_rate * 100 * 2))  # Penalty for outliers
        else:
            consistency = 100.0

        scores["consistency"] = float(consistency)

        # Overall score (weighted average)
        overall = completeness * 0.4 + uniqueness * 0.3 + consistency * 0.3
        scores["overall"] = float(overall)

        # Rating
        if overall >= 90:
            rating = "Excellent"
        elif overall >= 75:
            rating = "Good"
        elif overall >= 60:
            rating = "Fair"
        else:
            rating = "Poor"

        scores["rating"] = rating

        return scores

    def generate_report(self) -> str:
        """Generate a human-readable diagnostic report.

        Returns:
            Formatted report text
        """
        if not self.analysis_results:
            self.analyze()

        sections = []

        # Header
        sections.append("# Dataset Diagnostics Report\n")

        # Basic Info
        sections.append(self._report_basic_info())

        # Data Quality Score
        sections.append(self._report_data_quality())

        # Missing Values
        sections.append(self._report_missing_values())

        # Data Types
        sections.append(self._report_data_types())

        # Numerical Features
        if self.analysis_results.get("numerical_stats"):
            sections.append(self._report_numerical_features())

        # Categorical Features
        if self.analysis_results.get("categorical_stats"):
            sections.append(self._report_categorical_features())

        # Outliers
        if self.analysis_results.get("outliers"):
            sections.append(self._report_outliers())

        # Correlations
        if self.analysis_results.get("correlations"):
            sections.append(self._report_correlations())

        return "\n\n".join(sections)

    def _report_basic_info(self) -> str:
        """Generate basic info section."""
        info = self.analysis_results["basic_info"]
        return f"""## Basic Information

- **Rows:** {info['n_rows']:,}
- **Columns:** {info['n_columns']}
- **Memory Usage:** {info['memory_usage_mb']:.2f} MB
- **Duplicate Rows:** {info['duplicates']:,} ({info['duplicate_percentage']:.2f}%)
"""

    def _report_data_quality(self) -> str:
        """Generate data quality section."""
        scores = self.analysis_results["data_quality_score"]
        return f"""## Data Quality Score

- **Overall Score:** {scores['overall']:.1f}/100 ({scores['rating']})
- **Completeness:** {scores['completeness']:.1f}/100
- **Uniqueness:** {scores['uniqueness']:.1f}/100
- **Consistency:** {scores['consistency']:.1f}/100
"""

    def _report_missing_values(self) -> str:
        """Generate missing values section."""
        missing = self.analysis_results["missing_values"]
        sections = [f"""## Missing Values

- **Total Missing:** {missing['total_missing']:,}
- **Overall Missing Percentage:** {missing['overall_missing_percentage']:.2f}%
- **Columns with Missing Values:** {missing['columns_with_missing']}
"""]

        if missing["missing_by_column"]:
            sections.append("\n### Columns with Missing Values\n")
            for col_info in sorted(
                missing["missing_by_column"], key=lambda x: x["missing_percentage"], reverse=True
            )[:10]:
                sections.append(
                    f"- **{col_info['column']}:** {col_info['missing_count']:,} ({col_info['missing_percentage']:.2f}%)"
                )

        return "\n".join(sections)

    def _report_data_types(self) -> str:
        """Generate data types section."""
        types = self.analysis_results["data_types"]
        return f"""## Data Types

- **Numerical Features:** {types['n_numerical']}
- **Categorical Features:** {types['n_categorical']}
- **Datetime Features:** {types['n_datetime']}
"""

    def _report_numerical_features(self) -> str:
        """Generate numerical features section."""
        num_stats = self.analysis_results["numerical_stats"]
        sections = ["## Numerical Features\n"]

        for feat in num_stats.get("features", [])[:10]:  # Top 10
            sections.append(f"### {feat['column']}\n")
            sections.append(
                f"- **Mean:** {feat['mean']:.4f}, **Median:** {feat['median']:.4f}, **Std:** {feat['std']:.4f}"
            )
            sections.append(f"- **Range:** [{feat['min']:.4f}, {feat['max']:.4f}]")
            sections.append(
                f"- **Skewness:** {feat['skewness']:.4f}, **Kurtosis:** {feat['kurtosis']:.4f}"
            )
            if feat.get("is_normal") is not None:
                normality = "Yes" if feat["is_normal"] else "No"
                sections.append(
                    f"- **Normally Distributed:** {normality} (p={feat['normality_p_value']:.4f})"
                )

        return "\n".join(sections)

    def _report_categorical_features(self) -> str:
        """Generate categorical features section."""
        cat_stats = self.analysis_results["categorical_stats"]
        sections = ["## Categorical Features\n"]

        for feat in cat_stats.get("features", [])[:10]:  # Top 10
            sections.append(f"### {feat['column']}\n")
            sections.append(f"- **Unique Values:** {feat['n_unique']}")
            sections.append(f"- **Cardinality:** {feat['cardinality']}")
            sections.append(
                f"- **Most Frequent:** {feat['most_frequent']} ({feat['most_frequent_percentage']:.2f}%)"
            )

        return "\n".join(sections)

    def _report_outliers(self) -> str:
        """Generate outliers section."""
        outliers = self.analysis_results["outliers"]
        sections = ["## Outlier Detection\n"]

        for feat in sorted(
            outliers.get("features", []), key=lambda x: x["outliers_iqr_percentage"], reverse=True
        )[:10]:
            if feat["outliers_iqr"] > 0:
                sections.append(f"### {feat['column']}\n")
                sections.append(
                    f"- **IQR Method:** {feat['outliers_iqr']:,} outliers ({feat['outliers_iqr_percentage']:.2f}%)"
                )
                sections.append(
                    f"- **Z-Score Method:** {feat['outliers_zscore']:,} outliers ({feat['outliers_zscore_percentage']:.2f}%)"
                )

        return "\n".join(sections)

    def _report_correlations(self) -> str:
        """Generate correlations section."""
        corr = self.analysis_results["correlations"]
        sections = ["## Feature Correlations\n"]

        if corr.get("high_correlations"):
            sections.append(f"**High Correlations Found:** {corr['n_high_correlations']}\n")
            for pair in corr["high_correlations"][:10]:
                sections.append(
                    f"- **{pair['feature_1']}** ↔ **{pair['feature_2']}:** {pair['correlation']:.4f}"
                )

        if corr.get("target_correlations"):
            sections.append("\n### Correlation with Target\n")
            for item in corr["target_correlations"]:
                sections.append(f"- **{item['feature']}:** {item['correlation']:.4f}")

        return "\n".join(sections)

    def save_report(self, output_path: Union[str, Path]) -> Path:
        """Save diagnostic report to a file.

        Args:
            output_path: Path to save the report

        Returns:
            Path to the saved file
        """
        from pathlib import Path

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = self.generate_report()
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

        return output_path
