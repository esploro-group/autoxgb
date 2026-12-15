"""Model card generation for ML models.

This module generates comprehensive model cards following best practices
for model documentation, transparency, and responsible AI.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


# Confusion-matrix cells are counts; never print them as 0.0000.
_COUNT_METRICS = frozenset(
    {"true_negatives", "false_positives", "false_negatives", "true_positives"}
)


class ModelCardGenerator:
    """Generate model cards with comprehensive model documentation.

    Model cards provide standardized documentation including:
    - Model details (architecture, training data, performance)
    - Intended use cases and limitations
    - Performance metrics across different data slices
    - Ethical considerations and bias analysis

    Args:
        model_name: Name of the model
        model_version: Version identifier
        model_type: Type of model (e.g., "XGBoost Classifier")
        task_type: ML task type ("classification" or "regression")

    Example:
        >>> generator = ModelCardGenerator(
        ...     model_name="Customer Churn Predictor",
        ...     model_version="1.0.0",
        ...     model_type="XGBoost Classifier",
        ...     task_type="classification"
        ... )
        >>> generator.add_training_details(n_samples=10000, n_features=50)
        >>> generator.add_performance_metrics({"accuracy": 0.92, "f1_score": 0.89})
        >>> card = generator.generate()
    """

    def __init__(
        self,
        model_name: str,
        model_version: str = "1.0.0",
        model_type: str = "XGBoost",
        task_type: str = "classification",
    ):
        self.model_name = model_name
        self.model_version = model_version
        self.model_type = model_type
        self.task_type = task_type

        self.training_details: Dict[str, Any] = {}
        self.performance_metrics: Dict[str, Dict[str, float]] = {}
        self.feature_info: Dict[str, Any] = {}
        self.intended_use: List[str] = []
        self.limitations: List[str] = []
        self.ethical_considerations: List[str] = []
        self.bias_metrics: Dict[str, Any] = {}
        self.preprocessing_steps: List[str] = []
        self.hyperparameters: Dict[str, Any] = {}

        self.created_date = datetime.now().strftime("%Y-%m-%d")

    def add_training_details(
        self,
        n_samples: int,
        n_features: Optional[int] = None,
        training_duration: Optional[float] = None,
        validation_strategy: str = "train_test_split",
        test_size: float = 0.2,
        validation_info: Optional[Dict[str, Any]] = None,
        manifest: Optional[Dict[str, Any]] = None,
    ) -> "ModelCardGenerator":
        """Add training dataset and process details.

        Args:
            n_samples: Number of training samples
            n_features: Number of features
            training_duration: Training time in seconds
            validation_strategy: Validation approach used
            test_size: Proportion of data used for validation
            validation_info: Optional trainer summary with the recorded window boundaries
            manifest: Reproducibility record captured by the fitted trainer

        Returns:
            Self for method chaining
        """
        self.training_details = {
            "n_samples": n_samples,
            "manifest": manifest,
            "n_features": n_features,
            "training_duration": training_duration,
            "validation_strategy": validation_strategy,
            "test_size": test_size,
            "validation_info": validation_info,
        }
        return self

    def add_performance_metrics(
        self, metrics: Dict[str, float], dataset: str = "validation"
    ) -> "ModelCardGenerator":
        """Add performance metrics.

        Args:
            metrics: Dictionary of metric names and values
            dataset: Which dataset the metrics are from

        Returns:
            Self for method chaining
        """
        self.performance_metrics[dataset] = metrics
        return self

    def add_feature_info(
        self,
        feature_names: Optional[List[str]],
        feature_importance: Optional[Dict[str, float]] = None,
        categorical_features: Optional[List[str]] = None,
        numerical_features: Optional[List[str]] = None,
        *,
        encoded: bool = False,
    ) -> "ModelCardGenerator":
        """Add feature information.

        Args:
            feature_names: List of feature names
            feature_importance: Feature importance scores
            categorical_features: Categorical input columns, if known
            numerical_features: Numerical input columns, if known
            encoded: Whether feature_names describes the features after encoding

        Returns:
            Self for method chaining
        """
        self.feature_info = {
            "feature_names": feature_names,
            "feature_importance": feature_importance or {},
            "categorical_features": categorical_features,
            "numerical_features": numerical_features,
            "n_features": len(feature_names) if feature_names is not None else None,
            "encoded": encoded,
        }
        return self

    def add_intended_use(self, use_cases: List[str]) -> "ModelCardGenerator":
        """Add intended use cases.

        Args:
            use_cases: List of intended use case descriptions

        Returns:
            Self for method chaining
        """
        self.intended_use = use_cases
        return self

    def add_limitations(self, limitations: List[str]) -> "ModelCardGenerator":
        """Add model limitations.

        Args:
            limitations: List of known limitations

        Returns:
            Self for method chaining
        """
        self.limitations = limitations
        return self

    def add_ethical_considerations(self, considerations: List[str]) -> "ModelCardGenerator":
        """Add ethical considerations.

        Args:
            considerations: List of ethical considerations

        Returns:
            Self for method chaining
        """
        self.ethical_considerations = considerations
        return self

    def add_bias_metrics(self, bias_metrics: Dict[str, Any]) -> "ModelCardGenerator":
        """Add bias analysis results.

        Args:
            bias_metrics: Bias metrics from BiasAnalyzer

        Returns:
            Self for method chaining
        """
        self.bias_metrics = bias_metrics
        return self

    def add_preprocessing_steps(self, steps: List[str]) -> "ModelCardGenerator":
        """Add preprocessing pipeline steps.

        Args:
            steps: List of preprocessing step descriptions

        Returns:
            Self for method chaining
        """
        self.preprocessing_steps = steps
        return self

    def add_hyperparameters(self, params: Dict[str, Any]) -> "ModelCardGenerator":
        """Add model hyperparameters.

        Args:
            params: Dictionary of hyperparameter names and values

        Returns:
            Self for method chaining
        """
        self.hyperparameters = params
        return self

    def generate(self) -> str:
        """Generate the model card as a formatted string.

        Returns:
            Formatted model card text
        """
        sections = []

        # Header
        sections.append(self._generate_header())

        # Model Details
        sections.append(self._generate_model_details())

        # Intended Use
        if self.intended_use:
            sections.append(self._generate_intended_use())

        # Training Data
        if self.training_details:
            sections.append(self._generate_training_data())
            if manifest := self.training_details.get("manifest"):
                sections.append(self._generate_reproducibility(manifest))

        # Performance
        if self.performance_metrics:
            sections.append(self._generate_performance())

        # Features
        if self.feature_info:
            sections.append(self._generate_features())

        # Preprocessing
        if self.preprocessing_steps:
            sections.append(self._generate_preprocessing())

        # Hyperparameters
        if self.hyperparameters:
            sections.append(self._generate_hyperparameters())

        # Bias Analysis
        if self.bias_metrics:
            sections.append(self._generate_bias_analysis())

        # Limitations
        if self.limitations:
            sections.append(self._generate_limitations())

        # Ethical Considerations
        if self.ethical_considerations:
            sections.append(self._generate_ethical_considerations())

        return "\n\n".join(sections)

    def _generate_header(self) -> str:
        """Generate header section."""
        return f"""# Model Card: {self.model_name}

**Version:** {self.model_version}
**Date:** {self.created_date}
**Model Type:** {self.model_type}
**Task:** {self.task_type.capitalize()}
"""

    def _generate_model_details(self) -> str:
        """Generate model details section."""
        return f"""## Model Details

- **Algorithm:** {self.model_type}
- **Task Type:** {self.task_type}
- **Version:** {self.model_version}
- **Created:** {self.created_date}
"""

    def _generate_intended_use(self) -> str:
        """Generate intended use section."""
        use_cases = "\n".join(f"- {use}" for use in self.intended_use)
        return f"""## Intended Use

{use_cases}
"""

    def _generate_training_data(self) -> str:
        """Generate training data section."""
        details = self.training_details
        lines = ["## Training Data\n", f"- **Number of Samples:** {details['n_samples']:,}"]
        if details["n_features"] is not None:
            lines.append(f"- **Number of Features:** {details['n_features']}")
        lines.append(f"- **Validation Strategy:** {details['validation_strategy']}")
        info = details.get("validation_info") or {}
        unit = " of observed timestamps" if info.get("split_by") == "period" else ""
        lines.append(f"- **Test Set Size:** {details['test_size'] * 100:.1f}%{unit}")

        def exclusions(window: Dict[str, Any]) -> str:
            if "excluded_rows" not in window:
                return ""
            rows = window["excluded_rows"]
            n = window["excluded_entities"]
            return (
                f", excluded {rows} training row{'s' if rows != 1 else ''} "
                f"({n} distinct ID{'s' if n != 1 else ''})"
            )

        if stopping := info.get("early_stopping"):
            counts = [
                str(f["n_estimators"]) for f in info["folds"] if f["best_iteration"] is not None
            ]
            summary = (
                f"median of {', '.join(counts)} = {stopping['n_estimators']}"
                if counts
                else f"no valid inner splits, using cap of {stopping['cap']}"
            )
            lines.append(f"- **n_estimators chosen by early stopping:** {summary}")
        pbo = info.get("pbo")
        if pbo and pbo["probability"] is not None:
            lines.append(f"- **Tuning mean ({info['tuning_metric']}):** {info['tuning_mean']:.4f}")
            lines.append(
                f"- **Probability of backtest overfitting (PBO):** {pbo['probability']:.1%} "
                f"({pbo['complete_trials']} complete trials, {pbo['excluded_trials']} excluded, "
                f"{pbo['blocks']} blocks). This estimates how often the best trial on half the "
                "tuning blocks ranks below the median on the other half."
            )
        if "pruned_trials" in info:
            lines.append(f"- **Pruned trials:** {info['pruned_trials']}")
        if info.get("entity_column") is not None:
            lines.append(f"- **Entity isolation:** `{info['entity_column']}`")
        if info.get("holdout_period"):
            start, end = info["holdout_period"]
            lines.append(
                f"- **Holdout:** {start} to {end}" + exclusions(info.get("holdout_exclusions", {}))
            )
        purged = info.get("strategy") == "purged_kfold"
        if purged:
            lines.append("- **Purged k-fold:** tuning can train on rows after the test window.")
        for fold in info.get("folds", []):
            training = (
                f"{fold['train_rows']} training rows, {fold['purged_rows']} purged, "
                f"{fold['embargoed_rows']} embargoed"
                if purged
                else f"train through {fold['train_end']}"
            )
            if reason := fold.get("early_stopping_fallback"):
                training += f" (early stopping skipped: {reason})"
            lines.append(
                f"- **Fold {fold['fold']}:** {training}, "
                f"test from {fold['test_start']} to {fold['test_end']}" + exclusions(fold)
            )
        if details["training_duration"] is not None:
            lines.append(f"- **Training Duration:** {details['training_duration']:.2f}s")
        return "\n".join(lines)

    @staticmethod
    def _generate_reproducibility(manifest: Dict[str, Any]) -> str:
        lines = [
            "## Reproducibility\n",
            f"- **Trained at (UTC):** {manifest['trained_at']}",
            f"- **Training rows:** {manifest['n_rows']}",
            f"- **Training data SHA-256:** `{manifest['data_sha256']}`",
            f"- **Platform:** {manifest['platform']}",
        ]
        if period := manifest.get("time_range"):
            lines.append(f"- **Training range:** {period[0]} to {period[1]}")
        if manifest.get("random_seed") is not None:
            lines.append(f"- **Random seed:** {manifest['random_seed']}")
        if commit := manifest.get("git_commit"):
            lines.append(f"- **Git commit:** `{commit}`")
        for name, version in manifest["versions"].items():
            lines.append(f"- **{name}:** {version}")
        return "\n".join(lines)

    def _generate_performance(self) -> str:
        """Generate performance section."""
        sections = ["## Performance Metrics\n"]

        for dataset, metrics in self.performance_metrics.items():
            title = dataset[:1].upper() + dataset[1:]
            if dataset.lower() in ("validation", "train", "training", "test", "holdout"):
                title += " Set"
            sections.append(f"### {title}\n")
            for metric, value in metrics.items():
                is_count = metric in _COUNT_METRICS or metric.endswith("_count")
                if (
                    isinstance(value, float)
                    and value.is_integer()
                    and (is_count or abs(value) >= 1)
                ):
                    sections.append(f"- **{metric}:** {int(value):,}")
                elif isinstance(value, float):
                    sections.append(f"- **{metric}:** {value:.4f}")
                else:
                    sections.append(f"- **{metric}:** {value}")
            sections.append("")  # blank line so the next heading renders

        return "\n".join(sections)

    def _generate_features(self) -> str:
        """Generate features section."""
        info = self.feature_info
        sections = ["## Features\n"]

        categorical = info["categorical_features"]
        numerical = info["numerical_features"]
        if categorical is not None and numerical is not None:
            sections.append(
                f"- **Input columns:** {len(categorical) + len(numerical)} "
                f"({len(categorical)} categorical, {len(numerical)} numerical)"
            )
        elif categorical is not None:
            sections.append(f"- **Categorical Features:** {len(categorical)}")
        elif numerical is not None:
            sections.append(f"- **Numerical Features:** {len(numerical)}")
        if info["n_features"] is not None:
            label = "Features after encoding" if info["encoded"] else "Total Features"
            sections.append(f"- **{label}:** {info['n_features']}")

        # Top important features
        importance = info.get("feature_importance", {})
        if importance:
            sections.append("\n### Top 10 Most Important Features\n")
            sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
            for i, (feature, score) in enumerate(sorted_features, 1):
                sections.append(f"{i}. **{feature}:** {score:.4f}")

        return "\n".join(sections)

    def _generate_preprocessing(self) -> str:
        """Generate preprocessing section."""
        steps = "\n".join(f"{i}. {step}" for i, step in enumerate(self.preprocessing_steps, 1))
        return f"""## Preprocessing Pipeline

{steps}
"""

    def _generate_hyperparameters(self) -> str:
        """Generate hyperparameters section."""
        sections = ["## Hyperparameters\n"]
        for param, value in self.hyperparameters.items():
            sections.append(f"- **{param}:** {value}")
        return "\n".join(sections)

    def _generate_bias_analysis(self) -> str:
        """Generate bias analysis section."""
        sections = ["## Bias Analysis\n"]

        if "summary" in self.bias_metrics:
            sections.append(self.bias_metrics["summary"])

        if "group_metrics" in self.bias_metrics:
            sections.append("\n### Performance by Group\n")
            for group, metrics in self.bias_metrics["group_metrics"].items():
                sections.append(f"\n**{group}:**")
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        sections.append(f"- {metric}: {value:.4f}")
                    else:
                        sections.append(f"- {metric}: {value}")

        return "\n".join(sections)

    def _generate_limitations(self) -> str:
        """Generate limitations section."""
        limitations = "\n".join(f"- {lim}" for lim in self.limitations)
        return f"""## Limitations

{limitations}
"""

    def _generate_ethical_considerations(self) -> str:
        """Generate ethical considerations section."""
        considerations = "\n".join(f"- {cons}" for cons in self.ethical_considerations)
        return f"""## Ethical Considerations

{considerations}
"""

    def save(self, output_path: Union[str, Path]) -> Path:
        """Save model card to a file.

        Args:
            output_path: Path to save the model card

        Returns:
            Path to the saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        card_text = self.generate()
        with open(output_path, "w") as f:
            f.write(card_text)

        return output_path
