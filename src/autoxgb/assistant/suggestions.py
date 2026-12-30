"""Intelligent suggestions engine for AutoXGBoost.

This module analyzes datasets and provides actionable recommendations for:
- Missing features
- Data quality issues
- Feature engineering opportunities
- Model optimization
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd


class SuggestionType(Enum):
    """Types of suggestions."""

    MISSING_FEATURES = "missing_features"
    DATA_QUALITY = "data_quality"
    FEATURE_ENGINEERING = "feature_engineering"
    MODEL_OPTIMIZATION = "model_optimization"
    BEST_PRACTICE = "best_practice"


class Priority(Enum):
    """Suggestion priority levels."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Suggestion:
    """A single suggestion with action."""

    id: str
    type: SuggestionType
    priority: Priority
    title: str
    description: str
    impact: str  # Expected impact of applying the suggestion
    action: Optional[Callable] = None  # Function to apply the suggestion
    parameters: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly view (the callable `action` is omitted)."""
        return {
            "id": self.id,
            "type": self.type.value,
            "priority": self.priority.value,
            "title": self.title,
            "description": self.description,
            "impact": self.impact,
            "parameters": self.parameters,
        }


class SuggestionsEngine:
    """
    Intelligent suggestions engine for AutoXGBoost.

    Analyzes datasets and provides actionable recommendations.

    Example:
        >>> engine = SuggestionsEngine()
        >>> suggestions = engine.analyze(dataframe)
        >>> for sug in suggestions:
        ...     print(f"{sug.title}: {sug.description}")
    """

    def __init__(self):
        """Initialize suggestions engine."""
        self.suggestions: List[Suggestion] = []

    def analyze(self, df: pd.DataFrame, target_col: Optional[str] = None) -> List[Suggestion]:
        """
        Analyze dataset and generate suggestions.

        Args:
            df: DataFrame to analyze
            target_col: Target column name (optional)

        Returns:
            List of suggestions ordered by priority
        """
        self.suggestions = []

        # Run all analyzers
        self._check_missing_values(df)
        self._check_data_types(df)
        self._check_temporal_features(df)
        self._check_categorical_encoding(df)
        self._check_imbalance(df, target_col)
        self._check_outliers(df)
        self._check_correlations(df)
        self._check_feature_scaling(df)

        # Sort by priority
        priority_order = {
            Priority.CRITICAL: 0,
            Priority.HIGH: 1,
            Priority.MEDIUM: 2,
            Priority.LOW: 3,
        }
        self.suggestions.sort(key=lambda s: priority_order[s.priority])

        return self.suggestions

    def _check_missing_values(self, df: pd.DataFrame):
        """Check for missing values and suggest handling strategies."""
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100

        for col in missing[missing > 0].index:
            pct = missing_pct[col]

            if pct > 50:
                priority = Priority.HIGH
                action_desc = f"Consider dropping column (>{pct:.1f}% missing)"
            elif pct > 20:
                priority = Priority.MEDIUM
                action_desc = f"Apply advanced imputation ({pct:.1f}% missing)"
            else:
                priority = Priority.LOW
                action_desc = f"Apply simple imputation ({pct:.1f}% missing)"

            self.suggestions.append(
                Suggestion(
                    id=f"missing_{col}",
                    type=SuggestionType.DATA_QUALITY,
                    priority=priority,
                    title=f"Missing values in '{col}'",
                    description=f"{missing[col]:,} missing values ({pct:.1f}%)",
                    impact=action_desc,
                    parameters={"column": col, "missing_pct": pct},
                )
            )

    def _check_data_types(self, df: pd.DataFrame):
        """Check for potential data type issues."""
        for col in df.columns:
            # Check if numeric column is stored as object or string
            if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col].dtype):
                try:
                    # Try converting to numeric
                    numeric_vals = pd.to_numeric(df[col], errors="coerce")
                    if numeric_vals.notna().sum() / len(df) > 0.8:
                        self.suggestions.append(
                            Suggestion(
                                id=f"dtype_{col}",
                                type=SuggestionType.DATA_QUALITY,
                                priority=Priority.MEDIUM,
                                title=f"'{col}' should be numeric",
                                description="Column stored as text but contains numeric values",
                                impact="Convert to numeric for better model performance",
                                parameters={"column": col},
                            )
                        )
                except Exception:
                    pass

    def _check_temporal_features(self, df: pd.DataFrame):
        """Check for date columns and suggest temporal features."""
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                continue
            if "date" in str(col).lower() or "time" in str(col).lower():
                try:
                    # Try parsing as datetime
                    pd.to_datetime(df[col])

                    self.suggestions.append(
                        Suggestion(
                            id=f"temporal_{col}",
                            type=SuggestionType.MISSING_FEATURES,
                            priority=Priority.HIGH,
                            title=f"Generate temporal features from '{col}'",
                            description="Date column detected but no temporal features found",
                            impact="Add lag features, rolling statistics, seasonality indicators",
                            parameters={
                                "column": col,
                                "feature_types": ["lag", "rolling", "calendar"],
                            },
                        )
                    )
                except Exception:
                    pass

    def _check_categorical_encoding(self, df: pd.DataFrame):
        """Check for categorical columns that need encoding."""
        for col in df.select_dtypes(include=["object", "string", "category"]).columns:
            n_unique = df[col].nunique()

            if n_unique > 100:
                priority = Priority.MEDIUM
                method = "target encoding or hash encoding"
            elif n_unique > 10:
                priority = Priority.LOW
                method = "target encoding"
            else:
                priority = Priority.LOW
                method = "one-hot encoding"

            self.suggestions.append(
                Suggestion(
                    id=f"encoding_{col}",
                    type=SuggestionType.FEATURE_ENGINEERING,
                    priority=priority,
                    title=f"Encode categorical column '{col}'",
                    description=f"{n_unique} unique values",
                    impact=f"Apply {method} for model compatibility",
                    parameters={"column": col, "n_unique": n_unique, "method": method},
                )
            )

    def _check_imbalance(self, df: pd.DataFrame, target_col: Optional[str]):
        """Check for class imbalance in classification tasks."""
        if target_col and target_col in df.columns:
            value_counts = df[target_col].value_counts()

            # Check if it looks like a classification task
            if len(value_counts) <= 20:  # Likely classification
                # Calculate imbalance ratio
                min_class = value_counts.min()
                max_class = value_counts.max()
                ratio = max_class / min_class

                if ratio > 3:
                    if ratio > 10:
                        priority = Priority.HIGH
                        method = "SMOTE or ADASYN"
                    else:
                        priority = Priority.MEDIUM
                        method = "class weighting or oversampling"

                    self.suggestions.append(
                        Suggestion(
                            id="imbalance",
                            type=SuggestionType.MODEL_OPTIMIZATION,
                            priority=priority,
                            title="Class imbalance detected",
                            description=f"Imbalance ratio: {ratio:.1f}:1",
                            impact=f"Apply {method} to improve minority class performance",
                            parameters={"ratio": ratio, "method": method},
                        )
                    )

    def _check_outliers(self, df: pd.DataFrame):
        """Check for outliers in numeric columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            outliers = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
            outlier_pct = (outliers / len(df)) * 100

            if outlier_pct > 5:
                priority = Priority.MEDIUM if outlier_pct > 10 else Priority.LOW

                self.suggestions.append(
                    Suggestion(
                        id=f"outliers_{col}",
                        type=SuggestionType.DATA_QUALITY,
                        priority=priority,
                        title=f"Outliers in '{col}'",
                        description=f"{outliers:,} outliers ({outlier_pct:.1f}%)",
                        impact="Consider winsorization or robust scaling",
                        parameters={"column": col, "outlier_pct": outlier_pct},
                    )
                )

    def _check_correlations(self, df: pd.DataFrame):
        """Check for highly correlated features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr().abs()
            correlations = corr_matrix.to_numpy(dtype=float)

            # Find pairs with correlation > 0.9
            high_corr = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i + 1, len(corr_matrix.columns)):
                    correlation = float(correlations[i, j])
                    if correlation > 0.9:
                        high_corr.append(
                            (corr_matrix.columns[i], corr_matrix.columns[j], correlation)
                        )

            if high_corr:
                self.suggestions.append(
                    Suggestion(
                        id="high_correlation",
                        type=SuggestionType.FEATURE_ENGINEERING,
                        priority=Priority.LOW,
                        title=f"{len(high_corr)} highly correlated feature pairs",
                        description="Features with correlation > 0.9 detected",
                        impact="Consider removing redundant features to reduce multicollinearity",
                        parameters={"pairs": high_corr},
                    )
                )

    def _check_feature_scaling(self, df: pd.DataFrame):
        """Check if numeric features need scaling."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) > 0:
            # Check if features have very different scales
            ranges = df[numeric_cols].max() - df[numeric_cols].min()
            max_range = float(ranges.max())
            min_range = float(ranges[ranges > 0].min()) if (ranges > 0).any() else 1.0

            if max_range / min_range > 1000:
                self.suggestions.append(
                    Suggestion(
                        id="scaling",
                        type=SuggestionType.BEST_PRACTICE,
                        priority=Priority.LOW,
                        title="Features have different scales",
                        description=f"Range ratio: {max_range / min_range:.0f}:1",
                        impact="Apply StandardScaler or MinMaxScaler (AutoXGB does this automatically)",
                        parameters={"max_range": max_range, "min_range": min_range},
                    )
                )

    def get_suggestions_by_priority(self, priority: Priority) -> List[Suggestion]:
        """Get suggestions filtered by priority."""
        return [s for s in self.suggestions if s.priority == priority]

    def get_suggestions_by_type(self, suggestion_type: SuggestionType) -> List[Suggestion]:
        """Get suggestions filtered by type."""
        return [s for s in self.suggestions if s.type == suggestion_type]

    def format_suggestions(self, suggestions: Optional[List[Suggestion]] = None) -> str:
        """
        Format suggestions as markdown text.

        Args:
            suggestions: List of suggestions to format (uses all if None)

        Returns:
            Formatted markdown string
        """
        if suggestions is None:
            suggestions = self.suggestions

        if not suggestions:
            return "✅ No issues found! Your dataset looks good."

        output = "## 💡 Suggestions\n\n"

        # Group by type
        by_type: Dict[SuggestionType, List[Suggestion]] = {}
        for sug in suggestions:
            if sug.type not in by_type:
                by_type[sug.type] = []
            by_type[sug.type].append(sug)

        type_names = {
            SuggestionType.MISSING_FEATURES: "🔍 Missing Features",
            SuggestionType.DATA_QUALITY: "⚠️ Data Quality",
            SuggestionType.FEATURE_ENGINEERING: "🛠️ Feature Engineering",
            SuggestionType.MODEL_OPTIMIZATION: "🎯 Model Optimization",
            SuggestionType.BEST_PRACTICE: "✨ Best Practices",
        }

        priority_icons = {
            Priority.CRITICAL: "🔴",
            Priority.HIGH: "🟠",
            Priority.MEDIUM: "🟡",
            Priority.LOW: "🔵",
        }

        for sug_type, sugs in by_type.items():
            output += f"### {type_names[sug_type]}\n\n"
            for sug in sugs:
                icon = priority_icons[sug.priority]
                output += f"{icon} **{sug.title}**\n"
                output += f"- {sug.description}\n"
                output += f"- *Impact:* {sug.impact}\n\n"

        return output
