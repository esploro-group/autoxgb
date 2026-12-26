"""Unit tests for Finance templates."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.templates.finance import FinanceTemplate, FraudDetectionTemplate


def test_income_bracket_includes_zero_and_preserves_boundaries():
    income = pd.DataFrame({"income": [0, 1, 25000, 25001, 50000, 75000, 100000, 100001]})
    result = FinanceTemplate().engineer_features(income)["income_bracket"]
    assert result.tolist() == [
        "very_low",
        "very_low",
        "very_low",
        "low",
        "low",
        "medium",
        "high",
        "very_high",
    ]
    assert result.notna().all()


@pytest.fixture
def sample_credit_data():
    """Create sample credit scoring dataset."""
    np.random.seed(42)

    return pd.DataFrame(
        {
            "age": np.random.randint(20, 70, 100),
            "income": np.random.randint(20000, 150000, 100),
            "employment_status": np.random.choice(["employed", "self_employed", "unemployed"], 100),
            "credit_history_length": np.random.randint(6, 240, 100),
            "debt_to_income_ratio": np.random.uniform(0.1, 0.6, 100),
            "utilization_rate": np.random.uniform(0.0, 1.0, 100),
            "delinquencies": np.random.randint(0, 5, 100),
        }
    )


@pytest.fixture
def sample_fraud_data():
    """Create sample fraud detection dataset."""
    np.random.seed(42)

    return pd.DataFrame(
        {
            "transaction_amount": np.random.uniform(10, 5000, 100),
            "merchant_category": np.random.choice(["retail", "food", "travel", "online"], 100),
            "transaction_time": pd.date_range("2024-01-01", periods=100, freq="1h"),
            "card_present": np.random.choice([0, 1], 100),
            "international_transaction": np.random.choice([0, 1], 100, p=[0.9, 0.1]),
            "avg_transaction_amount": np.random.uniform(50, 500, 100),
        }
    )


def test_finance_template_initialization():
    """Test finance template initialization."""
    template = FinanceTemplate()

    assert template.template_name == "finance_credit_scoring"
    assert template.domain == "finance"
    assert template.use_case == "credit_scoring"
    assert len(template.required_features) > 0
    assert len(template.evaluation_metrics) > 0
    assert "race" in template.sensitive_columns


def test_finance_feature_engineering(sample_credit_data):
    """Test feature engineering for credit scoring."""
    template = FinanceTemplate()

    engineered = template.engineer_features(sample_credit_data)

    # Check new features created
    assert "income_bracket" in engineered.columns
    assert "log_income" in engineered.columns
    assert "credit_history_years" in engineered.columns
    assert "high_utilization" in engineered.columns
    assert "has_delinquencies" in engineered.columns

    # Check feature values are sensible
    assert engineered["log_income"].min() >= 0
    assert engineered["credit_history_years"].min() >= 0
    assert engineered["high_utilization"].isin([0, 1]).all()


def test_finance_data_validation(sample_credit_data):
    """Test data validation for finance template."""
    template = FinanceTemplate()

    # Valid data
    validation = template.validate_data(sample_credit_data)
    assert validation["valid"] is True
    assert len(validation["missing_required"]) == 0

    # Invalid data
    invalid_data = sample_credit_data.drop(columns=["age"])
    validation = template.validate_data(invalid_data)
    assert validation["valid"] is False
    assert "age" in validation["missing_required"]


def test_templates_no_longer_offer_hyperparameters_or_compliance(sample_credit_data):
    """#12: these were never applied by training, so they must not look usable."""
    template = FinanceTemplate()

    with pytest.raises(NotImplementedError, match="Optuna"):
        template.get_hyperparameters()
    with pytest.raises(NotImplementedError, match="compliance"):
        template.check_compliance(None, sample_credit_data)
    info = template.get_template_info()
    assert "hyperparameters" not in info and "compliance_checks" not in info


def test_credit_template_flags_protected_attributes(sample_credit_data):
    """The one data-reading credit check survives as a validation warning."""
    template = FinanceTemplate()

    clean = template.validate_data(sample_credit_data)
    assert clean["sensitive_columns"] == []
    assert not any("sensitive" in w for w in clean["warnings"])

    flagged = template.validate_data(sample_credit_data.assign(race="unknown"))
    assert flagged["valid"] is True
    assert flagged["sensitive_columns"] == ["race"]
    assert any("race" in w for w in flagged["warnings"])


def test_fraud_detection_template_initialization():
    """Test fraud detection template initialization."""
    template = FraudDetectionTemplate()

    assert template.template_name == "finance_fraud_detection"
    assert template.domain == "finance"
    assert template.use_case == "fraud_detection"
    assert "transaction_amount" in template.required_features


def test_fraud_detection_feature_engineering(sample_fraud_data):
    """Test feature engineering for fraud detection."""
    template = FraudDetectionTemplate()

    engineered = template.engineer_features(sample_fraud_data)

    # Check new features
    assert "log_amount" in engineered.columns
    assert "high_value_transaction" in engineered.columns
    assert "hour_of_day" in engineered.columns
    assert "is_weekend" in engineered.columns
    assert "is_night" in engineered.columns

    # Check time features
    assert engineered["hour_of_day"].min() >= 0
    assert engineered["hour_of_day"].max() < 24
    assert engineered["is_weekend"].isin([0, 1]).all()


def test_template_report_generation():
    """Test template report generation."""
    template = FinanceTemplate()

    report = template.generate_report()

    assert isinstance(report, str)
    assert template.template_name in report
    assert "Required Features" in report
    assert "Compliance Checks" not in report and "Hyperparameters" not in report
    assert "Sensitive Columns" in report and "race" in report
    assert "Alert Budget" in FraudDetectionTemplate().generate_report()


class HalfPercentTemplate(FinanceTemplate):
    """Test template with a half-percent alert budget."""

    alert_budget = 0.005


class TwoAndHalfPercentTemplate(FinanceTemplate):
    """Test template with a two-and-a-half-percent alert budget."""

    alert_budget = 0.025


@pytest.mark.parametrize(
    ("template", "expected_text"),
    [
        (HalfPercentTemplate(), "0.5% of training rows"),
        (TwoAndHalfPercentTemplate(), "2.5% of training rows"),
        (FraudDetectionTemplate(), "2% of training rows"),
    ],
)
def test_template_report_preserves_alert_budget_precision(template, expected_text):
    """Test that alert budgets retain fractional percentage precision."""
    report = template.generate_report()

    assert expected_text in report


def test_save_report_creates_missing_parent_dirs(tmp_path):
    """Test saving template report creates missing parent directories."""
    template = FinanceTemplate()
    output_path = tmp_path / "a" / "b" / "report.md"

    result = template.save_report(output_path)

    assert result == output_path
    assert output_path.is_file()
    assert output_path.read_text() == template.generate_report()


def test_fraud_template_parses_string_timestamps():
    """CSV input gives transaction_time as strings; time features must still be built."""
    df = pd.DataFrame(
        {
            "transaction_time": ["2026-01-05 23:30:00", "2026-01-10 12:00:00"],
            "transaction_amount": [120.0, 15.5],
            "merchant_category": ["online", "grocery"],
        }
    )
    out = FraudDetectionTemplate().engineer_features(df)
    assert out["hour_of_day"].tolist() == [23, 12]
    assert out["is_night"].tolist() == [1, 0]
    assert out["is_weekend"].tolist() == [0, 1]
    # The original column is left as it was.
    assert out["transaction_time"].tolist() == df["transaction_time"].tolist()


@pytest.mark.parametrize("calibration", [None, "isotonic"])
def test_fraud_cutoff_uses_training_only_and_survives_reload(tmp_path, calibration):
    from autoxgb.workspace import Workspace

    rng = np.random.default_rng(21)
    amount = rng.uniform(0, 100, 500)
    df = pd.DataFrame(
        {
            "transaction_time": pd.date_range("2024-01-01", periods=500, freq="h"),
            "transaction_amount": amount,
            "merchant_category": "online",
            "label": np.where(amount + rng.normal(0, 20, len(amount)) > 97, "yes", "no"),
        }
    )
    data = tmp_path / "transactions.csv"
    ws = Workspace(tmp_path / "ws")

    def train():
        df.sample(frac=1, random_state=1).to_csv(data, index=False)
        return ws.train(
            data,
            "label",
            time_column="transaction_time",
            n_trials=1,
            n_splits=2,
            random_seed=0,
            template="finance_fraud_detection",
            calibration=calibration,
        )

    meta = train()
    model_id = meta["model_id"]
    point = meta["validation"]["operating_point"]
    assert point["budget"] == FraudDetectionTemplate.alert_budget
    assert point["source"] == "last walk-forward fold"
    assert point["rows"] == meta["validation"]["folds"][-1]["test_rows"]
    assert meta["metrics"]["classification_threshold"] == 0.5
    assert "precision_at_2pct" in meta["metrics"]
    # #12: the template's headline metrics are all computed and recorded, and the
    # template sets no hyperparameters behind the search's back.
    names = FraudDetectionTemplate().evaluation_metrics
    assert meta["template_metrics"] == {name: meta["metrics"][name] for name in names}
    assert "scale_pos_weight" not in meta["best_params"]
    trainer = ws.load_trainer(model_id)
    assert trainer.validation_info["operating_point"] == point
    assert trainer.training_metrics == meta["metrics"]
    card = ws.model_card(model_id)["markdown"]
    info = meta["validation"]["calibration"]
    assert "## Probability calibration" in card and "Raw" in card
    assert f"{info['raw']['brier_score']:.6f}" in card
    if calibration:
        assert info["method"] == "sigmoid"
        assert info["fallback"] in card and "1,000" in card
        assert point["scale"] == "calibrated"
        assert f"{info['calibrated']['brier_score']:.6f}" in card
    else:
        assert "calibrated" not in info
        assert point["scale"] == "raw"
    assert "0.5" in card and "last walk-forward fold" in card
    assert "precision_at_2pct" in card
    assert "headline metrics of template `finance_fraud_detection`" in card
    assert f"Target alert rate: {point['budget']:.2%}" in card
    assert f"Holdout alert rate at that cutoff: {point['holdout_alert_rate']:.2%}" in card

    # Use full-precision scores for the comparison, even for tied probabilities.
    X = FraudDetectionTemplate().engineer_features(df.drop(columns="label"))
    scores = trainer.predict_proba(X)[:, 1].astype(float)
    truth = (df["label"].to_numpy()[400:] == "yes").astype(int)
    assert meta["metrics"]["brier_score"] == pytest.approx(np.mean((scores[400:] - truth) ** 2))
    expected = np.where(scores >= point["threshold"], "yes", "no")
    assert point["holdout_alert_rate"] == np.mean(expected[400:] == "yes")
    assert np.any(expected != trainer.predict(X))
    result = Workspace(tmp_path / "ws").predict(model_id, data_path=data, max_rows=len(df))
    loaded = pd.read_csv(data)
    order = pd.to_datetime(loaded["transaction_time"]).argsort()
    np.testing.assert_array_equal(np.asarray(result["predictions"])[order], expected)
    np.testing.assert_allclose(np.asarray(result["probabilities"])[order, 1], scores, atol=1e-6)

    df.loc[400:, "transaction_amount"] = 1000
    df.loc[400:, "label"] = np.where(np.arange(100) % 2, "yes", "no")
    changed = train()
    updated = changed["validation"]["operating_point"]
    assert updated["threshold"] == point["threshold"]
    assert updated["holdout_alert_rate"] != point["holdout_alert_rate"]


def test_random_budget_uses_an_inner_split_but_plain_models_keep_their_labels(tmp_path):
    from autoxgb.workspace import Workspace

    x = np.arange(500)
    df = pd.DataFrame(
        {
            "transaction_amount": x % 37,
            "transaction_time": pd.date_range("2024-01-01", periods=len(x), freq="h"),
            "merchant_category": "online",
            "flag": (x % 37 > 29).astype(int),
        }
    )
    csv = tmp_path / "events.csv"
    df.to_csv(csv, index=False)
    ws = Workspace(tmp_path / "ws")
    meta = ws.train(csv, "flag", template="finance_fraud_detection", n_trials=1, random_seed=0)
    point = meta["validation"]["operating_point"]
    assert point["source"] == "inner training split"
    assert point["rows"] == 80

    plain = ws.train(csv, "flag", n_trials=1, random_seed=0)
    assert "operating_point" not in plain["validation"]
    assert "recall_at_5pct" in plain["metrics"]
    model_id = plain["model_id"]
    result = ws.predict(model_id, data_path=csv, max_rows=6)
    expected = ws.load_trainer(model_id).predict(pd.read_csv(csv).drop(columns="flag"))
    assert result["predictions"] == expected[:6].tolist()
    assert result["truncated"] and len(result["probabilities"]) == 6


def test_constant_scores_do_not_set_an_alert_everything_cutoff():
    from autoxgb import AutoXGBTrainer

    X = pd.DataFrame({"x": np.ones(120)})
    trainer = AutoXGBTrainer(task="classification", n_trials=1)
    with pytest.warns(UserWarning, match="No distinct out-of-fold scores"):
        trainer.fit(X, np.arange(len(X)) % 2, alert_budget=0.02)
    assert "operating_point" not in trainer.validation_info
    assert "Using 0.5" in trainer.validation_info["alert_budget_warning"]


@pytest.mark.parametrize("present", [[], ["income", "recent_inquiries"]])
def test_missing_features_and_messages_follow_declared_order(present):
    template = FinanceTemplate()
    data = pd.DataFrame({name: [1] for name in present})
    result = template.validate_data(data)
    required = [name for name in template.required_features if name not in present]
    optional = [name for name in template.optional_features if name not in present]

    assert result["missing_required"] == required
    assert result["missing_optional"] == optional
    assert result["errors"] == [f"Missing required features: {', '.join(required)}"]
    assert result["warnings"] == [f"Missing optional features: {', '.join(optional)}"]
    assert result["valid"] is False


def test_no_missing_features_produces_no_missing_messages():
    template = FinanceTemplate()
    data = pd.DataFrame(
        {name: [1] for name in template.required_features + template.optional_features}
    )
    result = template.validate_data(data)

    assert result["missing_required"] == []
    assert result["missing_optional"] == []
    assert result["errors"] == []
    assert result["warnings"] == []
    assert result["valid"] is True
