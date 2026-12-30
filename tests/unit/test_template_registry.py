"""Unit tests for TemplateRegistry."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.templates import FinanceTemplate, get_registry
from autoxgb.templates.base import REPORTED_METRICS


def test_registry_initialization():
    """Test registry initialization and auto-registration."""
    registry = get_registry()

    templates = registry.list_templates()
    assert len(templates) > 0
    assert "finance_credit_scoring" in templates
    assert "finance_fraud_detection" in templates
    assert "retail_customer_churn" in templates
    assert "healthcare_risk_stratification" in templates


def test_get_template():
    """Test retrieving a template by name."""
    registry = get_registry()

    template = registry.get_template("finance_credit_scoring")
    assert template is not None
    assert template.domain == "finance"
    assert template.use_case == "credit_scoring"


def test_get_template_not_found():
    """Test error when template not found."""
    registry = get_registry()

    with pytest.raises(ValueError, match="Template .* not found"):
        registry.get_template("nonexistent_template")


def test_get_templates_by_domain():
    """Test filtering templates by domain."""
    registry = get_registry()

    finance_templates = registry.get_templates_by_domain("finance")
    assert len(finance_templates) >= 2  # At least credit scoring and fraud detection

    for template in finance_templates:
        assert template.domain.lower() == "finance"


def test_get_templates_by_use_case():
    """Test filtering templates by use case."""
    registry = get_registry()

    # Get all templates first to see what's available
    assert registry.list_templates()

    # Try a known use case
    credit_templates = registry.get_templates_by_use_case("credit_scoring")
    assert len(credit_templates) >= 1

    for template in credit_templates:
        assert template.use_case.lower() == "credit_scoring"


def test_get_template_info():
    """Test getting template information as DataFrame."""
    registry = get_registry()

    # All templates
    info_all = registry.get_template_info()
    assert isinstance(info_all, pd.DataFrame)
    assert len(info_all) > 0
    assert "template_name" in info_all.columns
    assert "domain" in info_all.columns

    # Specific template
    info_single = registry.get_template_info("finance_credit_scoring")
    assert len(info_single) == 1
    assert info_single["template_name"].iloc[0] == "finance_credit_scoring"


def test_recommend_template():
    """Test template recommendation based on data."""
    registry = get_registry()

    # Create sample data matching finance template
    data = pd.DataFrame(
        {
            "age": [25, 30, 45],
            "income": [50000, 75000, 100000],
            "employment_status": ["employed", "employed", "self_employed"],
            "credit_history_length": [24, 60, 120],
        }
    )

    recommendations = registry.recommend_template(data, domain="finance")

    assert len(recommendations) > 0
    assert all("template_name" in rec for rec in recommendations)
    assert all("match_score" in rec for rec in recommendations)

    # Recommendations should be sorted by match score
    scores = [rec["match_score"] for rec in recommendations]
    assert scores == sorted(scores, reverse=True)


def test_recommend_template_combines_domain_and_use_case():
    """Passing both domain and use_case filters by both (case-insensitively)."""
    registry = get_registry()
    data = pd.DataFrame({"a": [1]})

    recs = registry.recommend_template(data, domain="finance", use_case="fraud_detection")
    assert [r["template_name"] for r in recs] == ["finance_fraud_detection"]

    recs_case = registry.recommend_template(data, domain="FINANCE", use_case="Fraud_Detection")
    assert [r["template_name"] for r in recs_case] == ["finance_fraud_detection"]

    assert registry.recommend_template(data, domain="finance", use_case="customer_churn") == []

    only_use_case = registry.recommend_template(data, use_case="fraud_detection")
    assert only_use_case
    assert all(r["use_case"].lower() == "fraud_detection" for r in only_use_case)


def test_generate_catalog():
    """Test catalog generation."""
    registry = get_registry()

    catalog = registry.generate_catalog()

    assert isinstance(catalog, str)
    assert "Domain Template Catalog" in catalog
    assert "Finance" in catalog or "finance" in catalog
    assert "Retail" in catalog or "retail" in catalog


def test_save_catalog_creates_missing_parent_dirs(tmp_path):
    """Test saving catalog creates missing parent directories."""
    registry = get_registry()
    output_path = tmp_path / "a" / "b" / "catalog.md"

    result = registry.save_catalog(output_path)

    assert result == output_path
    assert output_path.is_file()
    assert output_path.read_text() == registry.generate_catalog()


def test_template_validation():
    """Test data validation against template requirements."""
    registry = get_registry()
    template = registry.get_template("finance_credit_scoring")

    # Valid data
    valid_data = pd.DataFrame(
        {
            "age": [25, 30, 45],
            "income": [50000, 75000, 100000],
            "employment_status": ["employed", "employed", "self_employed"],
            "credit_history_length": [24, 60, 120],
        }
    )

    validation = template.validate_data(valid_data)
    assert validation["valid"] is True
    assert len(validation["missing_required"]) == 0

    # Invalid data (missing required features)
    invalid_data = pd.DataFrame(
        {
            "age": [25, 30, 45],
            "income": [50000, 75000, 100000],
        }
    )

    validation = template.validate_data(invalid_data)
    assert validation["valid"] is False
    assert len(validation["missing_required"]) > 0


@pytest.mark.parametrize("name", get_registry().list_templates())
def test_templates_only_advertise_what_training_uses(name):
    """#12: no unapplied hyperparameters or compliance checks; metrics are reported ones."""
    template = get_registry().get_template(name)
    info = template.get_template_info()

    assert "hyperparameters" not in info and "compliance_checks" not in info
    assert not hasattr(template, "recommended_hyperparameters")
    assert not hasattr(template, "compliance_checks")
    assert template.evaluation_metrics
    assert set(template.evaluation_metrics) <= REPORTED_METRICS
    assert "compliance" not in template.description.lower()


@pytest.mark.parametrize(
    "attr, value",
    [
        ("recommended_hyperparameters", {"scale_pos_weight": 50}),
        ("compliance_checks", ["fair_lending_check"]),
        ("evaluation_metrics", ["roc_auc", "lift_at_k"]),
    ],
)
def test_custom_template_with_unapplied_settings_is_rejected(attr, value):
    class Custom(FinanceTemplate):
        def _configure(self):
            super()._configure()
            setattr(self, attr, value)

    with pytest.raises(ValueError, match=attr if attr != "evaluation_metrics" else "lift_at_k"):
        Custom()


def test_regression_template_metrics_reach_metadata_and_card(tmp_path):
    from autoxgb.workspace import Workspace

    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
            "price": rng.uniform(5, 15, n),
            "units": rng.uniform(50, 150, n),
        }
    )
    csv = tmp_path / "demand.csv"
    df.to_csv(csv, index=False)
    ws = Workspace(tmp_path / "ws")
    meta = ws.train(
        csv, "units", task="regression", n_trials=1, template="retail_demand_forecasting"
    )

    names = get_registry().get_template("retail_demand_forecasting").evaluation_metrics
    assert meta["template_metrics"] == {name: meta["metrics"][name] for name in names}
    card = ws.model_card(meta["model_id"])["markdown"]
    assert "headline metrics of template `retail_demand_forecasting`" in card

    plain = ws.train(csv, "units", task="regression", n_trials=1)
    assert plain["template_metrics"] is None
