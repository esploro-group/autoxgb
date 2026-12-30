"""Model card generation for ML models.

This module generates comprehensive model cards following best practices
for model documentation, transparency, and responsible AI.
"""

from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

FOLD_TUNING_NOTE = (
    "These folds were used for tuning, so their scores may be optimistic. "
    "Use the out-of-time holdout to assess performance."
)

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
        model_format: Saved format from trainer.saved_format_, when known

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
        model_format: str | None = None,
    ):
        self.model_name = model_name
        self.model_version = model_version
        self.model_type = model_type
        self.task_type = task_type
        self.model_format = model_format
        self.development_note: Optional[str] = None
        self.target: Optional[str] = None
        self.template: Optional[str] = None
        self.model_sha256: Optional[str] = None

        self.training_details: Dict[str, Any] = {}
        self.holdout_intervals: dict[str, Any] | None = None
        self.performance_metrics: Dict[str, Dict[str, float]] = {}
        self.gains_table: List[Dict[str, Any]] = []
        self.positive_class: Any = None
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

    def add_gains_table(
        self, bands: List[Dict[str, Any]], positive_class: Any
    ) -> "ModelCardGenerator":
        """Add aggregate score bands from the binary holdout."""
        self.gains_table = bands
        self.positive_class = positive_class
        return self

    def add_feature_info(
        self,
        feature_names: Optional[List[str]],
        feature_importance: Optional[Dict[str, float]] = None,
        categorical_features: Optional[List[str]] = None,
        numerical_features: Optional[List[str]] = None,
        *,
        encoded: bool = False,
        time_column: str | None = None,
        encoded_feature_count: int | None = None,
        monotone_constraints: dict[str, int] | None = None,
    ) -> "ModelCardGenerator":
        """Add feature information.

        Args:
            feature_names: List of feature names
            feature_importance: Feature importance scores
            categorical_features: Categorical input columns, if known
            numerical_features: Numerical input columns, if known
            encoded: Whether feature_names describes the features after encoding
            time_column: Input column used for time ordering, excluded from predictors
            encoded_feature_count: Fitted feature count when feature_names lists raw inputs
            monotone_constraints: Directions keyed by numeric input feature.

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
            "time_column": time_column,
            "encoded_feature_count": encoded_feature_count,
            "monotone_constraints": monotone_constraints,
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
        details = self._generate_model_details()
        if self.model_format in ("native", "pickle"):
            details += f"- **Saved format:** {self.model_format}\n"
        sections.append(details)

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

        validation = self.training_details.get("validation_info") or {}
        if scores := validation.get("stability_scores"):
            sections.append("## Stability monitoring\n\nScore PSI uses " + ", ".join(scores) + ".")
        if calibration := validation.get("calibration"):
            sections.append(self._generate_calibration(calibration))

        if self.gains_table:
            sections.append(self._generate_gains_table())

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

        # Adverse Action Reasons
        sections.append(self._generate_adverse_action_reasons())

        # Limitations
        sections.append(self._generate_limitations())

        # Ethical Considerations
        if self.ethical_considerations:
            sections.append(self._generate_ethical_considerations())

        return "\n\n".join(sections)

    def to_dict(self, governance: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Project the same card data onto the versioned JSON representation."""
        info = self.training_details.get("validation_info") or {}
        manifest = self.training_details.get("manifest") or {}
        label = info.get("holdout_label", "holdout")
        metrics = self.performance_metrics.get(label)
        development = self.development_note is not None
        out_of_time = not development and label == "out-of-time holdout"
        holdout = (governance or {}).get("holdout")
        period = info.get("holdout_period")
        holdout_window = period if out_of_time else None
        oot_metrics = metrics if out_of_time else None
        holdout_state = "evaluated" if out_of_time else None
        if holdout:
            window = holdout["window"]
            holdout_window = [window["start"], window.get("end")]
            if holdout["state"] == "sealed":
                holdout_state = "sealed"
            elif holdout.get("unsealed_for") == self.model_version:
                holdout_state = "evaluated"
                oot_metrics = {
                    key: value
                    for key, value in (holdout.get("metrics") or {}).items()
                    if isinstance(value, (int, float))
                }
            else:
                holdout_state = "unsealed_for_other_model"
        datasets = {
            (
                "development validation slice" + name[len(label) :]
                if development and (name == label or name.startswith(label + ","))
                else name
            ): values
            for name, values in self.performance_metrics.items()
        }
        return {
            "schema_version": 1,
            "model_id": self.model_version,
            "model_name": self.model_name,
            "task": self.task_type,
            "target": self.target,
            "template": self.template,
            "created_date": self.created_date,
            "training_rows": manifest.get("n_rows"),
            "input_rows": self.training_details.get("n_samples"),
            "validation": {
                "strategy": info.get("strategy"),
                "description": self.training_details.get("validation_strategy"),
                "split_by": info.get("split_by"),
                "n_splits": info.get("n_splits"),
                "gap": info.get("gap"),
                "label_horizon": info.get("label_horizon"),
                "embargo": info.get("embargo"),
                "folds": info.get("folds", []),
                "validation_period": period,
                "scope": "development" if development else "validation",
            },
            "holdout_window": holdout_window,
            "holdout_state": holdout_state,
            "training_metrics": self.performance_metrics.get(
                "training", self.performance_metrics.get("train")
            ),
            "out_of_time_metrics": oot_metrics,
            "performance_metrics": datasets,
            "features": self.feature_info.get("feature_names"),
            "time_column": self.feature_info.get("time_column"),
            "data_sha256": manifest.get("data_sha256"),
            "model_sha256": self.model_sha256,
            "intended_use": self.intended_use,
            "limitations": self.limitations,
            "development_note": self.development_note,
        }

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
        details = f"""## Model Details

- **Algorithm:** {self.model_type}
- **Task Type:** {self.task_type}
- **Version:** {self.model_version}
- **Created:** {self.created_date}
"""
        if self.target is not None:
            details += f"- **Target:** `{self.target}`\n"
        if self.template is not None:
            details += f"- **Template:** `{self.template}`\n"
        if self.model_sha256 is not None:
            details += f"- **Model SHA-256:** `{self.model_sha256}`\n"
        return details

    def _generate_intended_use(self) -> str:
        """Generate intended use section."""
        use_cases = "\n".join(f"- {use}" for use in self.intended_use)
        return f"""## Intended Use

{use_cases}
"""

    @property
    def _validation_sample(self) -> str:
        return "development slice" if self.development_note else "holdout"

    def _generate_training_data(self) -> str:
        """Generate training data section."""
        details = self.training_details
        lines = ["## Training Data\n", f"- **Number of Samples:** {details['n_samples']:,}"]
        if details["n_features"] is not None:
            lines.append(f"- **Number of Features:** {details['n_features']}")
        strategy = details["validation_strategy"]
        info = details.get("validation_info") or {}
        if self.development_note:
            if info.get("time_column"):
                strategy = strategy.replace(
                    "an out-of-time holdout", "a development validation slice"
                )
            else:
                strategy = f"Development validation: {strategy}"
        lines.append(f"- **Validation Strategy:** {strategy}")
        unit = " of observed timestamps" if info.get("split_by") == "period" else ""
        size_label = "Development validation size" if self.development_note else "Test Set Size"
        lines.append(f"- **{size_label}:** {details['test_size'] * 100:.1f}%{unit}")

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
                f"- **{self._validation_sample.capitalize()}:** {start} to {end}"
                + exclusions(info.get("holdout_exclusions", {}))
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
        if self.development_note:
            sections.append(f"{self.development_note}\n")

        info = self.training_details.get("validation_info") or {}
        if any("classification_threshold" in m for m in self.performance_metrics.values()):
            sections.append(
                "Accuracy, precision, recall, F1 and confusion counts use a 0.5 threshold. "
                f"Budget metrics rank the {self._validation_sample} separately. "
                "Ties can raise the alert rate.\n"
            )
        if warning := info.get("alert_budget_warning"):
            sections.append(f"{warning}\n")
        if point := info.get("operating_point"):
            sections.append(
                f"Workspace predictions flag scores at or above {point['threshold']:.6g}. "
                f"The cutoff was chosen on the {point['source']} ({point['rows']} rows). "
                f"Score scale: {point.get('scale', 'raw')}. "
                f"Target alert rate: {point['budget']:.2%}. "
                f"{self._validation_sample.capitalize()} alert rate at that cutoff: "
                f"{point['holdout_alert_rate']:.2%}.\n"
            )
        tuned_on_folds = info.get("strategy") in ("walk_forward", "purged_kfold")
        for dataset, metrics in self.performance_metrics.items():
            is_holdout = dataset.lower() == str(info.get("holdout_label", "holdout")).lower()
            title = dataset[:1].upper() + dataset[1:]
            if dataset.lower() in ("validation", "train", "training", "test", "holdout"):
                title += " Set"
            if self.development_note and dataset == info.get("holdout_label", "holdout"):
                title = "Development validation slice"
            sections.append(f"### {title}\n")
            if tuned_on_folds and dataset in ("walk-forward", "purged k-fold"):
                sections.append(f"{FOLD_TUNING_NOTE}\n")
            for metric, value in metrics.items():
                intervals = (self.holdout_intervals or {}).get("intervals", {})
                interval = intervals.get(metric) if is_holdout else None
                is_count = metric in _COUNT_METRICS or metric.endswith("_count")
                if interval is not None and isinstance(value, (int, float)):
                    sections.append(
                        f"- **{metric}:** {value:.4f} "
                        f"(90% interval: {interval[0]:.4f} to {interval[1]:.4f})"
                    )
                elif (
                    isinstance(value, float)
                    and value.is_integer()
                    and (is_count or abs(value) >= 1)
                ):
                    sections.append(f"- **{metric}:** {int(value):,}")
                elif isinstance(value, float):
                    sections.append(f"- **{metric}:** {value:.4f}")
                else:
                    sections.append(f"- **{metric}:** {value}")
            if is_holdout and self.holdout_intervals is not None:
                result = self.holdout_intervals
                if (periods := result.get("periods")) is not None:
                    sections.append(f"- **Holdout periods:** {periods}")
                if "method" in result:
                    sections.append(
                        f"- **90% percentile bootstrap:** {result['method']}; "
                        f"{result['n_valid']}/{result['n_resamples']} valid resamples; "
                        f"seed {result['seed']}."
                    )
                if reason := result["reason"]:
                    sections.append(f"- **Intervals omitted:** {reason}")
                else:
                    sections.append(
                        "- Alert cutoffs are recalculated at 1%, 2% and 5% in each resample; "
                        "ties may raise the actual alert rate. These are not intervals at a "
                        "fixed deployment threshold. The model was not refit."
                    )
            sections.append("")  # blank line so the next heading renders

        return "\n".join(sections)

    def _generate_calibration(self, info: dict[str, Any]) -> str:
        lines = [f"## Probability calibration ({self._validation_sample})", ""]
        if info["method"]:
            lines.append(
                f"Fitted {info['method']} on {info['rows']:,} pooled walk-forward predictions. "
                "Fold models saw less history than the final model. Compare both scores below."
            )
            lines.append("SHAP values explain the underlying model before calibration.")
            if info.get("fallback"):
                lines.append(info["fallback"])
        else:
            lines.append("No calibration was fitted.")
        lines.append(
            f"Lower Brier scores, ECE and MCE are better. Each table groups the same {self._validation_sample} "
            "by its own predicted probabilities, highest first. Ties stay together."
        )
        for key in ("raw", "calibrated"):
            if key not in info:
                continue
            result = info[key]
            summary = f"Brier score {result['brier_score']:.6f}"
            for name in ("ece", "mce"):
                value = result.get(name)
                if value is not None and isfinite(value):
                    summary += f", {name.upper()} {value:.4f}"
            lines.extend(
                [
                    "",
                    f"### {key.title()} probabilities ({summary})",
                    "",
                    "| Count | Mean predicted | Observed positive rate |",
                    "| ---: | ---: | ---: |",
                ]
            )
            for band in result["bands"]:
                lines.append(
                    f"| {band['count']} | {band['expected']:.2%} | {band['observed']:.2%} |"
                )
        return "\n".join(lines)

    def _generate_gains_table(self) -> str:
        def display(value: Optional[float], *, percent: bool = False) -> str:
            if value is None or not isfinite(value):
                return "N/A"
            return f"{value:.1f}%" if percent else f"{value:.4f}"

        lines = [
            f"## Score bands ({self._validation_sample})",
            "",
            f"Highest scores first. Bads are rows with the positive label {self.positive_class!r}. "
            "Ties stay together. Bands have at least 10 rows unless the entire "
            f"{self._validation_sample} is smaller.",
            "",
            "| Band | Score range | Count | Bads | Bad rate | Cum. bads | Cum. goods | Band KS |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in self.gains_table:
            lines.append(
                f"| {row['band']} | {row['min_score']:.4f} to {row['max_score']:.4f} "
                f"| {row['count']} | {row['bads']} | {row['bad_rate']:.1%} "
                f"| {display(row['cum_bads_pct'], percent=True)} "
                f"| {display(row['cum_goods_pct'], percent=True)} | {display(row['ks'])} |"
            )
        lines.extend(
            [
                "",
                "Band KS is the cumulative positive share minus the cumulative negative share "
                "at each band boundary. The maximum over all thresholds can be higher.",
            ]
        )
        return "\n".join(lines)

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
        if info["encoded_feature_count"] is not None:
            if info["n_features"] is not None:
                if categorical is None or numerical is None:
                    sections.append(f"- **Input columns:** {info['n_features']}")
                time_column = info["time_column"]
                if time_column is not None and time_column in info["feature_names"]:
                    sections.append(f"- **Time column:** `{time_column}`")
                    sections.append(
                        f"- **Input features excluding time:** {info['n_features'] - 1}"
                    )
            sections.append(f"- **Features after encoding:** {info['encoded_feature_count']}")
        elif info["n_features"] is not None:
            label = "Features after encoding" if info["encoded"] else "Total Features"
            sections.append(f"- **{label}:** {info['n_features']}")

        if constraints := info.get("monotone_constraints"):
            sections.append("\n### Monotone constraints\n")
            for name, sign in sorted(constraints.items()):
                direction = "non-decreasing" if sign == 1 else "non-increasing"
                sections.append(f"- `{name}` ({direction})")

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

    def _generate_adverse_action_reasons(self) -> str:
        """Generate the adverse-action reason-code methodology and non-causality note."""
        return "\n".join(
            [
                "## Adverse Action Reasons",
                "",
                "Per-decision principal reasons are computed via `Workspace.reason_codes()`, "
                "the `adverse_action_reasons` MCP tool, or `autoxgb reasons`. TreeSHAP "
                "contributions on encoded features are summed back to their source input "
                "columns, filtered to adverse (positive-class) contributions only, ranked by "
                "magnitude up to `max_reasons` (default 4), and optionally mapped through a "
                "YAML or CSV reason-code table whose SHA-256 digest is recorded in the output.",
                "",
                "**Non-causal caveat:** SHAP attributions decompose the model's log-odds or "
                "raw score relative to the training baseline; they are associational model "
                "explanations, not causal claims, and changing a listed feature does not by "
                "itself guarantee a different decision.",
            ]
        )

    def _generate_limitations(self) -> str:
        """Keep caller notes and derive caveats from the recorded fit, if available."""
        notes = self.limitations or [
            "Check performance again before using the model on a different population or period."
        ]
        lines = ["## Limitations", ""]
        lines.extend(f"- {note}" for note in notes)
        info = self.training_details.get("validation_info") or {}
        if info.get("strategy") in ("walk_forward", "purged_kfold"):
            lines.append(
                "- Fold metrics are tuning scores. Selecting the best trial can make them "
                "optimistic. Evaluate the chosen model on the later holdout."
            )
        elif info.get("tuning") == "holdout" or info.get("strategy") == "user_validation_set":
            lines.append(
                "- The reported validation set was also used for tuning. "
                "Use separate data to estimate performance."
            )
        if (info.get("pbo") or {}).get("probability") is not None:
            lines.append(
                "- PBO measures selection within this search. It cannot predict a change "
                "in the population or market regime."
            )
        if any(fold.get("early_stopping_fallback") for fold in info.get("folds", [])):
            lines.append(
                "- Folds without a usable early stopping split used the tree cap. "
                "Check the fallback reasons in the training details."
            )
        if self.task_type == "classification":
            lines.append(
                "- Classification scores alone do not establish probability calibration. "
                "Compare predicted probabilities with observed frequencies."
            )
        lines.extend(
            [
                "",
                "[Model review and reproducibility]"
                "(https://github.com/esploro-group/autoxgb/blob/main/docs/model-risk.md)",
            ]
        )
        return "\n".join(lines)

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
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(card_text)

        return output_path
