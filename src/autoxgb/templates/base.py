"""Base class for domain-specific templates."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

# Metric names a template may list in ``evaluation_metrics``: keys that
# ``AutoXGBTrainer`` reports in ``training_metrics``. Binary classification adds
# the ranking metrics (Gini, KS, Brier, alert budgets); regression the error metrics.
REPORTED_METRICS = frozenset(
    {
        "hit_rate",
        "information_coefficient",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "log_loss",
        "gini_coefficient",
        "ks_statistic",
        "brier_score",
        *(f"{kind}_at_{pct}pct" for kind in ("precision", "recall") for pct in (1, 2, 5)),
        "mae",
        "mse",
        "rmse",
        "r2_score",
        "mape",
    }
)

# Settings older templates declared but training never applied (#12).
_UNAPPLIED = {
    "recommended_hyperparameters": (
        "training does not apply template hyperparameters; Optuna searches them"
    ),
    "compliance_checks": (
        "templates do not run compliance checks; list sensitive column names in "
        "`sensitive_columns` to have them flagged by validate_data"
    ),
}


class DomainTemplate(ABC):
    """Base class for domain-specific ML templates.

    When ``Workspace.train`` is given a template, the template:

    - checks the data for its required and optional columns (``validate_data``);
    - flags columns named in ``sensitive_columns`` (for example protected
      attributes or direct identifiers) as warnings in that validation;
    - adds domain features (``engineer_features``), at training and prediction time;
    - names the headline metrics (``evaluation_metrics``) copied from the
      holdout metrics into ``template_metrics`` in the model metadata;
    - optionally sets ``alert_budget``, the share of training rows used to pick a
      binary operating threshold.

    Templates do not set hyperparameters or run compliance checks.
    """

    alert_budget: Optional[float] = None

    def __init__(
        self,
        template_name: str,
        domain: str,
        use_case: str,
        description: str,
    ):
        """Initialize domain template.

        Args:
            template_name: Unique template identifier
            domain: Industry domain (e.g., 'finance', 'retail')
            use_case: Specific use case (e.g., 'credit_scoring')
            description: Template description

        Raises:
            ValueError: If ``evaluation_metrics`` names a metric that training
                does not report, or the template sets a field that training
                would ignore (``recommended_hyperparameters``, ``compliance_checks``).
        """
        self.template_name = template_name
        self.domain = domain
        self.use_case = use_case
        self.description = description

        # Template configuration
        self.evaluation_metrics: List[str] = []
        self.required_features: List[str] = []
        self.optional_features: List[str] = []
        self.sensitive_columns: List[str] = []

        # Initialize template-specific settings
        self._configure()
        self._check_configuration()

    def _check_configuration(self) -> None:
        """Reject settings that training would silently ignore."""
        for attr, reason in _UNAPPLIED.items():
            if getattr(self, attr, None):
                raise ValueError(f"Template {self.template_name!r} sets {attr}, but {reason}.")
        unknown = [m for m in self.evaluation_metrics if m not in REPORTED_METRICS]
        if unknown:
            raise ValueError(
                f"Template {self.template_name!r} lists evaluation metrics that training does "
                f"not report: {', '.join(unknown)}. Use names from REPORTED_METRICS."
            )

    @abstractmethod
    def _configure(self) -> None:
        """Configure template-specific settings.

        This method should set:
        - required_features
        - optional_features
        - evaluation_metrics (names from ``REPORTED_METRICS``)
        - sensitive_columns (optional)
        """
        pass

    @abstractmethod
    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply domain-specific feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        pass

    def validate_data(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Validate that data meets template requirements.

        Args:
            data: Input DataFrame

        Returns:
            Validation results with warnings and errors
        """
        results: Dict[str, Any] = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "missing_required": [],
            "missing_optional": [],
            "sensitive_columns": [],
        }

        # Check required features
        missing_required = [
            feature for feature in self.required_features if feature not in data.columns
        ]
        if missing_required:
            results["valid"] = False
            results["errors"].append(f"Missing required features: {', '.join(missing_required)}")
            results["missing_required"] = list(missing_required)

        # Check optional features
        missing_optional = [
            feature for feature in self.optional_features if feature not in data.columns
        ]
        if missing_optional:
            results["warnings"].append(f"Missing optional features: {', '.join(missing_optional)}")
            results["missing_optional"] = list(missing_optional)

        sensitive = [col for col in self.sensitive_columns if col in data.columns]
        if sensitive:
            results["warnings"].append(
                f"Columns this template flags as sensitive: {', '.join(sensitive)}. "
                "They are used as features unless you drop them; review before use."
            )
            results["sensitive_columns"] = sensitive

        return results

    def get_hyperparameters(self) -> Dict[str, Any]:
        """Removed: templates do not set hyperparameters.

        Raises:
            NotImplementedError: Always. Training searches hyperparameters with Optuna.
        """
        raise NotImplementedError(
            "Domain templates do not set hyperparameters; training searches them with "
            "Optuna and records the chosen values in best_params."
        )

    def get_evaluation_metrics(self) -> List[str]:
        """Get the headline metrics for this domain.

        Returns:
            Names of metrics that training reports (see ``REPORTED_METRICS``)
        """
        return self.evaluation_metrics.copy()

    def check_compliance(self, model: Any, data: pd.DataFrame) -> Dict[str, Any]:
        """Removed: templates do not run compliance checks.

        Raises:
            NotImplementedError: Always. Use ``validate_data`` for the sensitive-column
                flags, and ``autoxgb.reporting.BiasAnalyzer`` for group metrics.
        """
        raise NotImplementedError(
            "Domain templates do not run compliance checks. validate_data() flags "
            "sensitive columns; use autoxgb.reporting.BiasAnalyzer for group metrics."
        )

    def get_template_info(self) -> Dict[str, Any]:
        """Get template information.

        Returns:
            Template metadata and configuration
        """
        return {
            "template_name": self.template_name,
            "domain": self.domain,
            "use_case": self.use_case,
            "description": self.description,
            "required_features": list(self.required_features),
            "optional_features": list(self.optional_features),
            "evaluation_metrics": list(self.evaluation_metrics),
            "sensitive_columns": list(self.sensitive_columns),
            "alert_budget": self.alert_budget,
        }

    def generate_report(self) -> str:
        """Generate template configuration report.

        Returns:
            Markdown-formatted report
        """
        info = self.get_template_info()

        report = f"""# {info['template_name']} Template

**Domain:** {info['domain']}
**Use Case:** {info['use_case']}
**Description:** {info['description']}

## Required Features
{self._format_list(info['required_features'])}

## Optional Features
{self._format_list(info['optional_features'])}

## Evaluation Metrics
{self._format_list(info['evaluation_metrics'])}

## Sensitive Columns (flagged when present)
{self._format_list(info['sensitive_columns'])}
"""
        if info["alert_budget"] is not None:
            report += (
                f"\n## Alert Budget\n{info['alert_budget'] * 100:g}% of training rows set the "
                "binary operating threshold\n"
            )
        return report

    def _format_list(self, items: List[str]) -> str:
        """Format list as markdown."""
        if not items:
            return "- None"
        return "\n".join(f"- {item}" for item in items)

    def save_report(self, output_path: Union[str, Path]) -> Path:
        """Save template report to file.

        Args:
            output_path: Path to save report

        Returns:
            Path to saved report
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = self.generate_report()
        output_path.write_text(report, encoding="utf-8")
        return output_path
