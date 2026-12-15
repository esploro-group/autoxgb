"""Model evaluation and metrics calculation."""

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class ModelEvaluator:
    """
    Comprehensive model evaluation with task-specific metrics.

    Provides:
    - Classification metrics (accuracy, precision, recall, F1, AUC)
    - Regression metrics (MAE, MSE, RMSE, R²)
    - Custom metric support
    - Evaluation reports
    """

    def __init__(self, task: str = "auto") -> None:
        """
        Initialize evaluator.

        Args:
            task: Task type ('classification', 'regression', or 'auto')
        """
        self.task = task
        self.metrics: Optional[Dict[str, float]] = None

    def _detect_task(self, y_true: np.ndarray) -> str:
        """Detect whether task is classification or regression."""
        # Check if values are all integers and limited in range
        unique_values = np.unique(y_true)
        if len(unique_values) <= 20 and np.all(y_true == y_true.astype(int)):
            return "classification"
        return "regression"

    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Evaluate model predictions.

        Args:
            y_true: True labels/values
            y_pred: Predicted labels/values
            y_pred_proba: Predicted probabilities (classification only)

        Returns:
            metrics: Dictionary of metric names and values
        """
        # Detect task type if auto
        task = self.task
        if task == "auto":
            task = self._detect_task(y_true)

        # Calculate appropriate metrics
        if task == "classification":
            self.metrics = self.evaluate_classification(y_true, y_pred, y_pred_proba)
        else:
            self.metrics = self.evaluate_regression(y_true, y_pred)

        return self.metrics

    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Calculate classification metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities

        Returns:
            metrics: Classification metrics
        """
        metrics: Dict[str, float] = {}

        # Basic metrics
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))

        # Check if binary or multiclass
        n_classes = len(np.unique(y_true))
        average = "binary" if n_classes == 2 else "weighted"

        metrics["precision"] = float(
            precision_score(y_true, y_pred, average=average, zero_division=0)
        )
        metrics["recall"] = float(recall_score(y_true, y_pred, average=average, zero_division=0))
        metrics["f1_score"] = float(f1_score(y_true, y_pred, average=average, zero_division=0))

        # AUC-ROC (only for binary or if probabilities provided)
        if y_pred_proba is not None:
            try:
                if n_classes == 2:
                    # Binary classification - use positive class probability
                    pos_proba = y_pred_proba[:, 1] if y_pred_proba.ndim == 2 else y_pred_proba
                    metrics["roc_auc"] = float(roc_auc_score(y_true, pos_proba))
                    metrics["gini_coefficient"] = float(2.0 * metrics["roc_auc"] - 1.0)
                    fpr, tpr, _ = roc_curve(y_true, pos_proba)
                    metrics["ks_statistic"] = float(np.max(tpr - fpr))
                else:
                    # Multiclass - use one-vs-rest
                    metrics["roc_auc"] = float(
                        roc_auc_score(y_true, y_pred_proba, multi_class="ovr", average="weighted")
                    )
            except (ValueError, IndexError):
                # Skip AUC if calculation fails
                pass

        # Confusion matrix stats
        cm = confusion_matrix(y_true, y_pred)
        if n_classes == 2:
            tn, fp, fn, tp = cm.ravel()
            metrics["true_negatives"] = float(tn)
            metrics["false_positives"] = float(fp)
            metrics["false_negatives"] = float(fn)
            metrics["true_positives"] = float(tp)

        return metrics

    def evaluate_regression(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate regression metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            metrics: Regression metrics
        """
        metrics: Dict[str, float] = {}

        # Basic regression metrics
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
        metrics["rmse"] = float(np.sqrt(metrics["mse"]))
        # "r2_score" is the name the trainer and CLI use, "r2" stays for
        # callers that already read it.
        metrics["r2"] = metrics["r2_score"] = float(r2_score(y_true, y_pred))

        # MAPE (avoid division by zero)
        try:
            metrics["mape"] = float(mean_absolute_percentage_error(y_true, y_pred))
        except (ValueError, ZeroDivisionError):
            # MAPE undefined when y_true contains zeros
            pass

        return metrics

    def generate_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate evaluation report.

        Args:
            output_path: Optional path to save report

        Returns:
            report: Formatted evaluation report
        """
        if self.metrics is None:
            raise ValueError("No metrics calculated. Call evaluate() first.")

        # Generate formatted report
        lines = ["=" * 60, "Model Evaluation Report", "=" * 60, ""]

        # Determine task type from metrics
        if "accuracy" in self.metrics:
            lines.append("Task: Classification")
            lines.append("-" * 60)
            lines.append(f"Accuracy:  {self.metrics['accuracy']:.4f}")
            lines.append(f"Precision: {self.metrics['precision']:.4f}")
            lines.append(f"Recall:    {self.metrics['recall']:.4f}")
            lines.append(f"F1 Score:  {self.metrics['f1_score']:.4f}")

            if "roc_auc" in self.metrics:
                lines.append(f"ROC AUC:   {self.metrics['roc_auc']:.4f}")
            if "gini_coefficient" in self.metrics:
                lines.append(f"Gini:      {self.metrics['gini_coefficient']:.4f}")
            if "ks_statistic" in self.metrics:
                lines.append(f"KS Stat:   {self.metrics['ks_statistic']:.4f}")

            if "true_positives" in self.metrics:
                lines.append("")
                lines.append("Confusion Matrix:")
                lines.append(f"  True Positives:  {self.metrics['true_positives']:.0f}")
                lines.append(f"  True Negatives:  {self.metrics['true_negatives']:.0f}")
                lines.append(f"  False Positives: {self.metrics['false_positives']:.0f}")
                lines.append(f"  False Negatives: {self.metrics['false_negatives']:.0f}")
        else:
            lines.append("Task: Regression")
            lines.append("-" * 60)
            lines.append(f"MAE:  {self.metrics['mae']:.4f}")
            lines.append(f"MSE:  {self.metrics['mse']:.4f}")
            lines.append(f"RMSE: {self.metrics['rmse']:.4f}")
            lines.append(f"R²:   {self.metrics['r2']:.4f}")

            if "mape" in self.metrics:
                lines.append(f"MAPE: {self.metrics['mape']:.4f}")

        lines.append("=" * 60)

        report = "\n".join(lines)

        # Save to file if requested
        if output_path:
            with open(output_path, "w") as f:
                f.write(report)

        return report
