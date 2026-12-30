"""SHAP-based model explainability."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class SHAPAnalyzer:
    """
    SHAP (SHapley Additive exPlanations) analyzer for model interpretability.

    Provides:
    - Feature importance rankings
    - Individual prediction explanations
    - Summary plots
    - Waterfall charts
    - Dependence plots
    """

    def __init__(self, model: Any, background_data: Optional[pd.DataFrame] = None) -> None:
        """
        Initialize SHAP analyzer.

        Args:
            model: Trained model to explain (XGBoost model)
            background_data: Background dataset for SHAP calculation
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is not installed. Install it with: pip install shap")

        self.model = model
        self.background_data = background_data

        self.explainer: Optional[Any] = None
        self.shap_values: Optional[np.ndarray] = None
        self.class_shap_values: Optional[np.ndarray] = None
        self.base_values: Optional[np.ndarray] = None
        self.feature_names: Optional[list[str]] = None
        self.data: Optional[pd.DataFrame] = None

    def fit(self, X: pd.DataFrame, n_samples: int = 100) -> "SHAPAnalyzer":
        """
        Initialize SHAP explainer.

        Args:
            X: Data to use for background distribution
            n_samples: Number of background samples

        Returns:
            self: Fitted analyzer
        """
        # Sample background data if needed
        if len(X) > n_samples:
            background = X.sample(n=n_samples, random_state=42)
        else:
            background = X

        self.background_data = background
        self.feature_names = list(X.columns)

        # Initialize TreeExplainer for XGBoost
        self.explainer = shap.TreeExplainer(self.model)

        return self

    def explain(self, X: pd.DataFrame) -> np.ndarray:
        """
        Calculate SHAP values for given data.

        For multiclass models (3D SHAP output), all classes are retained for
        :meth:`get_feature_importance`, while the returned per-row values and
        plots still use class 1.

        Args:
            X: Data to explain

        Returns:
            shap_values: SHAP values for each feature
        """
        if self.explainer is None:
            raise ValueError("Analyzer not fitted. Call fit() first.")

        # Store data for later use
        self.data = X
        self.feature_names = list(X.columns)

        # Calculate SHAP values
        shap_explanation = self.explainer(X)

        # Extract values (handle both classification and regression)
        if len(shap_explanation.shape) == 3:
            # Multi-output (binary with 2 classes or multiclass with >2 classes)
            # Retain full 3D values for multiclass feature importance; per-row
            # values and plots still use class 1.
            self.class_shap_values = shap_explanation.values
            self.shap_values = shap_explanation.values[:, :, 1]
            self.base_values = shap_explanation.base_values[:, 1]
        else:
            # Single output (regression or already single class)
            self.class_shap_values = None
            self.shap_values = shap_explanation.values
            self.base_values = shap_explanation.base_values

        return self.shap_values

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance based on mean absolute SHAP values.

        Returns:
            importance_df: DataFrame with feature names and importance scores
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values calculated. Call explain() first.")

        # Calculate mean absolute SHAP values (average over all classes for multiclass)
        if self.class_shap_values is not None and self.class_shap_values.shape[2] > 2:
            importance = np.abs(self.class_shap_values).mean(axis=(0, 2))
        else:
            importance = np.abs(self.shap_values).mean(axis=0)

        # Create DataFrame
        importance_df = pd.DataFrame({"feature": self.feature_names, "importance": importance})

        # Sort by importance
        importance_df = importance_df.sort_values("importance", ascending=False)
        importance_df = importance_df.reset_index(drop=True)

        return importance_df

    def plot_summary(
        self, save_path: Optional[Union[str, Path]] = None, max_display: int = 20
    ) -> None:
        """
        Create SHAP summary plot.

        Args:
            save_path: Optional path to save the plot
            max_display: Maximum number of features to display
        """
        if self.shap_values is None or self.data is None:
            raise ValueError("No SHAP values calculated. Call explain() first.")

        import matplotlib.pyplot as plt

        # Create summary plot
        shap.summary_plot(self.shap_values, self.data, max_display=max_display, show=False)

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            plt.close()
        else:
            plt.show()

    def plot_waterfall(
        self, instance_idx: int, save_path: Optional[Union[str, Path]] = None
    ) -> None:
        """
        Create waterfall plot for a single prediction.

        Args:
            instance_idx: Index of the instance to explain
            save_path: Optional path to save the plot
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values calculated. Call explain() first.")

        import matplotlib.pyplot as plt

        # Create explanation object for single instance
        exp = shap.Explanation(
            values=self.shap_values[instance_idx],
            base_values=self.base_values[instance_idx] if self.base_values is not None else 0,
            data=self.data.iloc[instance_idx].values if self.data is not None else None,
            feature_names=self.feature_names,
        )

        # Create waterfall plot
        shap.waterfall_plot(exp, show=False)

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            plt.close()
        else:
            plt.show()

    def plot_bar(self, save_path: Optional[Union[str, Path]] = None, max_display: int = 20) -> None:
        """
        Create bar plot of feature importance.

        Args:
            save_path: Optional path to save the plot
            max_display: Maximum number of features to display
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values calculated. Call explain() first.")

        import matplotlib.pyplot as plt

        shap.summary_plot(
            self.shap_values, self.data, plot_type="bar", max_display=max_display, show=False
        )

        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            plt.close()
        else:
            plt.show()

    def generate_report(self, output_dir: Union[str, Path]) -> Dict[str, Path]:
        """
        Generate comprehensive SHAP analysis report.

        Args:
            output_dir: Directory to save report files

        Returns:
            file_paths: Dictionary mapping report types to file paths
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values calculated. Call explain() first.")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        file_paths = {}

        # Generate summary plot
        summary_path = output_dir / "shap_summary.png"
        self.plot_summary(save_path=summary_path)
        file_paths["summary"] = summary_path

        # Generate bar plot
        bar_path = output_dir / "shap_importance.png"
        self.plot_bar(save_path=bar_path)
        file_paths["importance"] = bar_path

        # Generate waterfall for first few instances
        for i in range(min(3, len(self.shap_values))):
            waterfall_path = output_dir / f"shap_waterfall_{i}.png"
            self.plot_waterfall(instance_idx=i, save_path=waterfall_path)
            file_paths[f"waterfall_{i}"] = waterfall_path

        # Generate feature importance CSV
        importance_df = self.get_feature_importance()
        importance_csv = output_dir / "feature_importance.csv"
        importance_df.to_csv(importance_csv, index=False)
        file_paths["importance_csv"] = importance_csv

        # Generate text report
        report_path = output_dir / "shap_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("=" * 60 + "\n")
            f.write("SHAP Analysis Report\n")
            f.write("=" * 60 + "\n\n")

            f.write("Top 10 Most Important Features:\n")
            f.write("-" * 60 + "\n")
            for idx, row in importance_df.head(10).iterrows():
                f.write(f"{idx+1}. {row['feature']}: {row['importance']:.6f}\n")  # type: ignore[operator]  # pandas-stubs: index label is Hashable (RangeIndex here)

            f.write("\n" + "=" * 60 + "\n")
            f.write(f"Total features analyzed: {len(importance_df)}\n")
            f.write(f"Number of samples: {len(self.shap_values)}\n")
            f.write("=" * 60 + "\n")

        file_paths["report"] = report_path

        return file_paths
