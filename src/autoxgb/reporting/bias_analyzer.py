"""Bias and fairness analysis for ML models.

This module provides tools for analyzing model bias across different demographic
or sensitive groups, calculating fairness metrics, and generating bias reports.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class BiasAnalyzer:
    """Analyze model bias and fairness across different groups.

    Provides fairness metrics including:
    - Demographic parity (statistical parity)
    - Equal opportunity (TPR parity)
    - Equalized odds (TPR and FPR parity)
    - Predictive parity (PPV parity)
    - Performance metrics by group

    Args:
        predictions: Model predictions
        true_labels: True labels
        sensitive_features: DataFrame with sensitive attributes (e.g., gender, race)
        task_type: "classification" or "regression"

    Example:
        >>> analyzer = BiasAnalyzer(
        ...     predictions=y_pred,
        ...     true_labels=y_true,
        ...     sensitive_features=df[['gender', 'age_group']],
        ...     task_type="classification"
        ... )
        >>> metrics = analyzer.analyze()
        >>> report = analyzer.generate_report()
    """

    def __init__(
        self,
        predictions: Union[np.ndarray, pd.Series],
        true_labels: Union[np.ndarray, pd.Series],
        sensitive_features: pd.DataFrame,
        task_type: str = "classification",
    ):
        self.predictions = (
            np.array(predictions) if not isinstance(predictions, np.ndarray) else predictions
        )
        self.true_labels = (
            np.array(true_labels) if not isinstance(true_labels, np.ndarray) else true_labels
        )
        self.sensitive_features = sensitive_features.copy()
        if task_type not in ("classification", "regression"):
            raise ValueError(
                f"task_type must be 'classification' or 'regression', got {task_type!r}"
            )
        self.task_type = task_type
        self._validate_lengths()

        self.bias_metrics: Dict[str, Any] = {}

    def _validate_lengths(self) -> None:
        n_predictions = len(self.predictions)
        n_labels = len(self.true_labels)
        n_rows = len(self.sensitive_features)
        if not n_predictions == n_labels == n_rows:
            raise ValueError(
                "predictions, true_labels and sensitive_features must have the same length, "
                f"got {n_predictions}, {n_labels} and {n_rows}"
            )

    def holdout_report(
        self,
        min_group_size: int = 30,
        *,
        positive_label: str = "1",
        calibrated: bool = False,
        operating_threshold: float | None = None,
    ) -> str:
        """Describe a binary holdout using only groups large enough to display."""
        if self.task_type != "classification" or not all(
            np.isin(values, [0, 1]).all() for values in (self.predictions, self.true_labels)
        ):
            raise ValueError("Holdout group metrics require binary indicators")
        self._validate_lengths()
        if (
            isinstance(min_group_size, bool)
            or not isinstance(min_group_size, int)
            or min_group_size < 2
        ):
            raise ValueError("min_group_size must be an integer of at least 2")

        def show(value: float | None) -> str:
            return "N/A" if value is None else f"{value:.4f}"

        def label(value: Any) -> str:
            return " ".join(str(value).splitlines()).replace("|", r"\|")

        scale = "calibrated" if calibrated else "raw"
        cutoff = f">= {operating_threshold}" if operating_threshold is not None else "> 0.5"
        lines = [
            "### Holdout group metrics",
            "",
            f"Positive class: {label(positive_label)} ({scale} probability {cutoff}).",
            f"Groups with fewer than {min_group_size} holdout rows and missing group labels "
            "are excluded from both the tables and comparisons.",
            "Excluding an attribute from training cannot rule out proxies. "
            "These disparities do not explain their causes.",
        ]
        for column, series in self.sensitive_features.items():
            lines += [
                "",
                f"**{label(column)}**",
                "",
                "| Group | Rows | Selection rate | TPR | FPR |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            selection: list[float] = []
            tprs: list[float] = []
            fprs: list[float] = []
            for group, pos in series.groupby(series, observed=True, dropna=True).indices.items():
                if len(pos) < min_group_size:
                    continue
                actual = self.true_labels[pos] == 1
                predicted = self.predictions[pos] == 1
                rate = float(predicted.mean())
                tpr = float(predicted[actual].mean()) if actual.any() else None
                fpr = float(predicted[~actual].mean()) if (~actual).any() else None
                selection.append(rate)
                if tpr is not None:
                    tprs.append(tpr)
                if fpr is not None:
                    fprs.append(fpr)
                lines.append(
                    f"| {label(group)} | {len(pos)} | {show(rate)} | {show(tpr)} | {show(fpr)} |"
                )

            ratio = (
                min(selection) / max(selection) if len(selection) >= 2 and max(selection) else None
            )
            tpr_gap = max(tprs) - min(tprs) if len(tprs) >= 2 else None
            fpr_gap = max(fprs) - min(fprs) if len(fprs) >= 2 else None
            if not selection:
                lines.append("\nNo groups met the reporting minimum.")
            lines += [
                "",
                f"Selection-rate ratio: {show(ratio)}. TPR gap: {show(tpr_gap)}. "
                f"FPR gap: {show(fpr_gap)}.",
            ]
        lines += [
            "",
            "Selection rate is the predicted-positive share. TPR and FPR restrict that share "
            "to actual positives and negatives respectively. The ratio is minimum / maximum. "
            "Gaps are maximum minus minimum. N/A means a zero denominator or fewer than two "
            "defined rates for a comparison. "
            "[Selection-rate ratio](https://fairlearn.org/main/api_reference/generated/"
            "fairlearn.metrics.demographic_parity_ratio.html).",
        ]
        return "\n".join(lines)

    def analyze(self) -> Dict[str, Any]:
        """Run comprehensive bias analysis.

        Returns:
            Dictionary containing all bias metrics
        """
        if self.task_type == "classification":
            self.bias_metrics = self._analyze_classification_bias()
        elif self.task_type == "regression":
            self.bias_metrics = self._analyze_regression_bias()
        else:
            raise ValueError(
                f"task_type must be 'classification' or 'regression', got {self.task_type!r}"
            )

        return self.bias_metrics

    def _analyze_classification_bias(self) -> Dict[str, Any]:
        """Analyze bias for classification models."""
        results = {}

        for column in self.sensitive_features.columns:
            group_metrics = self._calculate_group_metrics_classification(column)
            fairness_metrics = self._calculate_fairness_metrics_classification(
                column, group_metrics
            )

            results[column] = {
                "group_metrics": group_metrics,
                "fairness_metrics": fairness_metrics,
                "summary": self._generate_fairness_summary(column, fairness_metrics),
            }

        return results

    def _analyze_regression_bias(self) -> Dict[str, Any]:
        """Analyze bias for regression models."""
        results = {}

        for column in self.sensitive_features.columns:
            group_metrics = self._calculate_group_metrics_regression(column)
            fairness_metrics = self._calculate_fairness_metrics_regression(column, group_metrics)

            results[column] = {
                "group_metrics": group_metrics,
                "fairness_metrics": fairness_metrics,
                "summary": self._generate_fairness_summary(column, fairness_metrics),
            }

        return results

    def _calculate_group_metrics_classification(self, sensitive_attr: str) -> Dict[str, Any]:
        """Calculate performance metrics for each group in classification."""
        groups = self.sensitive_features[sensitive_attr].unique()
        group_metrics = {}

        for group in groups:
            mask = self.sensitive_features[sensitive_attr] == group
            y_true_group = self.true_labels[mask]
            y_pred_group = self.predictions[mask]

            if len(y_true_group) == 0:
                continue

            # Calculate metrics
            metrics: Dict[str, Optional[float]] = {
                "size": int(len(y_true_group)),
                "accuracy": float(accuracy_score(y_true_group, y_pred_group)),
                "precision": float(
                    precision_score(y_true_group, y_pred_group, average="binary", zero_division=0)
                ),
                "recall": float(
                    recall_score(y_true_group, y_pred_group, average="binary", zero_division=0)
                ),
                "f1_score": float(
                    f1_score(y_true_group, y_pred_group, average="binary", zero_division=0)
                ),
            }

            # Calculate selection rate (positive prediction rate)
            metrics["selection_rate"] = float((y_pred_group == 1).sum() / len(y_pred_group))

            # Calculate confusion matrix metrics
            try:
                tn, fp, fn, tp = confusion_matrix(y_true_group, y_pred_group, labels=[0, 1]).ravel()
                metrics["true_positive_rate"] = float(tp / (tp + fn)) if (tp + fn) > 0 else None
                metrics["false_positive_rate"] = float(fp / (fp + tn)) if (fp + tn) > 0 else None
                metrics["true_negative_rate"] = float(tn / (tn + fp)) if (tn + fp) > 0 else None
                metrics["false_negative_rate"] = float(fn / (fn + tp)) if (fn + tp) > 0 else None
                metrics["positive_predictive_value"] = (
                    float(tp / (tp + fp)) if (tp + fp) > 0 else None
                )
            except Exception:
                # Handle cases with insufficient data
                pass

            group_metrics[str(group)] = metrics

        return group_metrics

    def _calculate_group_metrics_regression(self, sensitive_attr: str) -> Dict[str, Any]:
        """Calculate performance metrics for each group in regression."""
        groups = self.sensitive_features[sensitive_attr].unique()
        group_metrics = {}

        for group in groups:
            mask = self.sensitive_features[sensitive_attr] == group
            y_true_group = self.true_labels[mask]
            y_pred_group = self.predictions[mask]

            if len(y_true_group) == 0:
                continue

            # Calculate regression metrics
            mae = float(np.mean(np.abs(y_true_group - y_pred_group)))
            mse = float(np.mean((y_true_group - y_pred_group) ** 2))
            rmse = float(np.sqrt(mse))

            # R² score
            ss_res = np.sum((y_true_group - y_pred_group) ** 2)
            ss_tot = np.sum((y_true_group - np.mean(y_true_group)) ** 2)
            r2 = float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0

            group_metrics[str(group)] = {
                "size": int(len(y_true_group)),
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2": r2,
                "mean_prediction": float(np.mean(y_pred_group)),
                "mean_actual": float(np.mean(y_true_group)),
            }

        return group_metrics

    def _calculate_fairness_metrics_classification(
        self, sensitive_attr: str, group_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate fairness metrics for classification."""
        fairness: Dict[str, Any] = {}

        groups = list(group_metrics.keys())
        if len(groups) < 2:
            return fairness

        # Calculate disparities between groups
        selection_rates = [group_metrics[g]["selection_rate"] for g in groups]
        tpr_values = [
            v for g in groups if (v := group_metrics[g].get("true_positive_rate")) is not None
        ]
        fpr_values = [
            v for g in groups if (v := group_metrics[g].get("false_positive_rate")) is not None
        ]
        ppv_values = [
            v
            for g in groups
            if (v := group_metrics[g].get("positive_predictive_value")) is not None
        ]

        # Demographic parity (ratio of selection rates)
        fairness["demographic_parity_ratio"] = (
            float(min(selection_rates) / max(selection_rates)) if max(selection_rates) > 0 else 1.0
        )
        fairness["demographic_parity_difference"] = float(
            max(selection_rates) - min(selection_rates)
        )

        # Equal opportunity (TPR parity)
        if len(tpr_values) >= 2:
            if max(tpr_values) > 0:
                fairness["equal_opportunity_ratio"] = float(min(tpr_values) / max(tpr_values))
            fairness["equal_opportunity_difference"] = float(max(tpr_values) - min(tpr_values))
            fairness["tpr_difference"] = float(max(tpr_values) - min(tpr_values))

        if len(fpr_values) >= 2:
            fairness["fpr_difference"] = float(max(fpr_values) - min(fpr_values))

        # Predictive parity (PPV parity)
        if len(ppv_values) >= 2:
            if max(ppv_values) > 0:
                fairness["predictive_parity_ratio"] = float(min(ppv_values) / max(ppv_values))
            fairness["predictive_parity_difference"] = float(max(ppv_values) - min(ppv_values))

        # Overall fairness score (simple heuristic)
        fairness["overall_fairness_score"] = self._calculate_overall_fairness_score(fairness)

        return fairness

    def _calculate_fairness_metrics_regression(
        self, sensitive_attr: str, group_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate fairness metrics for regression."""
        fairness: Dict[str, Any] = {}

        groups = list(group_metrics.keys())
        if len(groups) < 2:
            return fairness

        # Calculate disparities in errors
        mae_values = [group_metrics[g]["mae"] for g in groups]
        rmse_values = [group_metrics[g]["rmse"] for g in groups]
        r2_values = [group_metrics[g]["r2"] for g in groups]

        # Error rate parity
        fairness["mae_ratio"] = (
            float(min(mae_values) / max(mae_values)) if max(mae_values) > 0 else 1.0
        )
        fairness["mae_difference"] = float(max(mae_values) - min(mae_values))

        fairness["rmse_ratio"] = (
            float(min(rmse_values) / max(rmse_values)) if max(rmse_values) > 0 else 1.0
        )
        fairness["rmse_difference"] = float(max(rmse_values) - min(rmse_values))

        # R² parity
        fairness["r2_difference"] = float(max(r2_values) - min(r2_values))

        # Overall fairness score
        fairness["overall_fairness_score"] = self._calculate_overall_fairness_score(fairness)

        return fairness

    def _calculate_overall_fairness_score(self, fairness_metrics: Dict[str, float]) -> float:
        """Calculate overall fairness score (0-100, higher is better)."""
        ratio_keys = (
            "demographic_parity_ratio",
            "equal_opportunity_ratio",
            "predictive_parity_ratio",
            "mae_ratio",
            "rmse_ratio",
        )
        valid_ratios = [
            fairness_metrics[key]
            for key in ratio_keys
            if key in fairness_metrics and fairness_metrics[key] is not None
        ]
        if valid_ratios:
            avg_ratio = np.mean(valid_ratios)
            return float(avg_ratio * 100)
        return 100.0

    def _generate_fairness_summary(
        self, sensitive_attr: str, fairness_metrics: Dict[str, float]
    ) -> str:
        """Generate human-readable fairness summary."""
        score = fairness_metrics.get("overall_fairness_score", 100)

        if score >= 90:
            assessment = "Excellent fairness"
        elif score >= 80:
            assessment = "Good fairness"
        elif score >= 70:
            assessment = "Moderate fairness concerns"
        else:
            assessment = "Significant fairness concerns"

        summary = f"{assessment} for {sensitive_attr} (score: {score:.1f}/100)"

        # Add specific concerns
        concerns = []
        if self.task_type == "classification":
            if fairness_metrics.get("demographic_parity_ratio", 1.0) < 0.8:
                concerns.append("demographic parity violation")
            if fairness_metrics.get("equal_opportunity_ratio", 1.0) < 0.8:
                concerns.append("equal opportunity violation")

        if concerns:
            summary += f". Concerns: {', '.join(concerns)}"

        return summary

    def generate_report(self) -> str:
        """Generate comprehensive bias report.

        Returns:
            Formatted bias report text
        """
        if not self.bias_metrics:
            self.analyze()

        sections = []

        # Header
        sections.append("# Bias and Fairness Analysis Report\n")

        sections.append(f"**Task Type:** {self.task_type.capitalize()}\n")
        sections.append(f"**Sensitive Attributes Analyzed:** {len(self.bias_metrics)}\n")

        # Analysis for each sensitive attribute
        for attr, results in self.bias_metrics.items():
            sections.append(f"## Analysis: {attr}\n")

            # Summary
            sections.append(f"**Summary:** {results['summary']}\n")

            # Group metrics
            sections.append("### Performance by Group\n")
            for group, metrics in results["group_metrics"].items():
                sections.append(f"\n**Group: {group}** (n={metrics['size']})")

                if self.task_type == "classification":
                    sections.append(f"- Accuracy: {metrics.get('accuracy', 0):.4f}")
                    sections.append(f"- Precision: {metrics.get('precision', 0):.4f}")
                    sections.append(f"- Recall: {metrics.get('recall', 0):.4f}")
                    sections.append(f"- F1 Score: {metrics.get('f1_score', 0):.4f}")
                    sections.append(f"- Selection Rate: {metrics.get('selection_rate', 0):.4f}")
                    if (
                        metrics.get("true_positive_rate") is not None
                        and metrics.get("false_positive_rate") is not None
                    ):
                        sections.append(
                            f"- TPR: {metrics['true_positive_rate']:.4f}, FPR: {metrics['false_positive_rate']:.4f}"
                        )
                else:
                    sections.append(f"- MAE: {metrics.get('mae', 0):.4f}")
                    sections.append(f"- RMSE: {metrics.get('rmse', 0):.4f}")
                    sections.append(f"- R²: {metrics.get('r2', 0):.4f}")

            # Fairness metrics
            sections.append("\n### Fairness Metrics\n")
            fairness = results["fairness_metrics"]

            if self.task_type == "classification":
                if "demographic_parity_ratio" in fairness:
                    sections.append(
                        f"- **Demographic Parity Ratio:** {fairness['demographic_parity_ratio']:.4f}"
                    )
                    sections.append(
                        f"- **Demographic Parity Difference:** {fairness['demographic_parity_difference']:.4f}"
                    )

                if "equal_opportunity_ratio" in fairness:
                    sections.append(
                        f"- **Equal Opportunity Ratio:** {fairness['equal_opportunity_ratio']:.4f}"
                    )
                    sections.append(
                        f"- **Equal Opportunity Difference:** {fairness['equal_opportunity_difference']:.4f}"
                    )

                if "predictive_parity_ratio" in fairness:
                    sections.append(
                        f"- **Predictive Parity Ratio:** {fairness['predictive_parity_ratio']:.4f}"
                    )
            else:
                if "mae_ratio" in fairness:
                    sections.append(f"- **MAE Ratio:** {fairness['mae_ratio']:.4f}")
                    sections.append(f"- **MAE Difference:** {fairness['mae_difference']:.4f}")

                if "rmse_ratio" in fairness:
                    sections.append(f"- **RMSE Ratio:** {fairness['rmse_ratio']:.4f}")

            sections.append(
                f"\n- **Overall Fairness Score:** {fairness['overall_fairness_score']:.1f}/100"
            )

        # Recommendations
        sections.append("\n## Recommendations\n")
        sections.append(self._generate_recommendations())

        return "\n".join(sections)

    def _generate_recommendations(self) -> str:
        """Generate recommendations based on bias analysis."""
        recommendations = []

        for attr, results in self.bias_metrics.items():
            score = results["fairness_metrics"].get("overall_fairness_score", 100)

            if score < 80:
                recommendations.append(f"- Consider rebalancing training data for {attr}")
                recommendations.append(
                    f"- Apply fairness constraints during model training for {attr}"
                )

                if self.task_type == "classification":
                    if results["fairness_metrics"].get("demographic_parity_ratio", 1.0) < 0.8:
                        recommendations.append(f"- Address demographic parity violation for {attr}")

        if not recommendations:
            recommendations.append("- No significant fairness concerns detected")
            recommendations.append("- Continue monitoring model performance across groups")

        return "\n".join(recommendations)

    def save_report(self, output_path: Union[str, Path]) -> Path:
        """Save bias report to a file.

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
