"""Unit tests for ModelCardGenerator."""

import json

import numpy as np
import pandas as pd
import pytest

from autoxgb.reporting.model_card import ModelCardGenerator
from autoxgb.workspace import Workspace


def test_model_card_initialization():
    """Test model card generator initialization."""
    generator = ModelCardGenerator(
        model_name="Test Model",
        model_version="1.0.0",
        model_type="XGBoost Classifier",
        task_type="classification",
    )

    assert generator.model_name == "Test Model"
    assert generator.model_version == "1.0.0"
    assert generator.model_type == "XGBoost Classifier"
    assert generator.task_type == "classification"


def test_add_training_details():
    """Test adding training details."""
    generator = ModelCardGenerator(
        model_name="Test Model",
        task_type="classification",
    )

    generator.add_training_details(
        n_samples=1000,
        n_features=20,
        training_duration=120.5,
        validation_strategy="train_test_split",
        test_size=0.2,
    )

    assert generator.training_details["n_samples"] == 1000
    assert generator.training_details["n_features"] == 20
    assert generator.training_details["training_duration"] == 120.5


def test_add_performance_metrics():
    """Test adding performance metrics."""
    generator = ModelCardGenerator(model_name="Test Model")

    metrics = {
        "accuracy": 0.92,
        "precision": 0.89,
        "recall": 0.91,
        "f1_score": 0.90,
    }

    generator.add_performance_metrics(metrics, dataset="validation")

    assert "validation" in generator.performance_metrics
    assert generator.performance_metrics["validation"]["accuracy"] == 0.92


def test_add_feature_info():
    """Test adding feature information."""
    generator = ModelCardGenerator(model_name="Test Model")

    feature_names = ["feature_1", "feature_2", "feature_3"]
    feature_importance = {"feature_1": 0.5, "feature_2": 0.3, "feature_3": 0.2}

    generator.add_feature_info(
        feature_names=feature_names,
        feature_importance=feature_importance,
        categorical_features=["feature_1"],
        numerical_features=["feature_2", "feature_3"],
    )

    assert generator.feature_info["n_features"] == 3
    assert len(generator.feature_info["categorical_features"]) == 1
    assert len(generator.feature_info["numerical_features"]) == 2


def test_add_intended_use():
    """Test adding intended use cases."""
    generator = ModelCardGenerator(model_name="Test Model")

    use_cases = [
        "Customer churn prediction",
        "Risk assessment in lending",
    ]

    generator.add_intended_use(use_cases)

    assert len(generator.intended_use) == 2
    assert "Customer churn prediction" in generator.intended_use


def test_add_limitations():
    """Test adding limitations."""
    generator = ModelCardGenerator(model_name="Test Model")

    limitations = [
        "May not generalize to different populations",
        "Requires similar preprocessing",
    ]

    generator.add_limitations(limitations)

    assert len(generator.limitations) == 2


def test_generate_basic_model_card():
    """Test generating a basic model card."""
    generator = ModelCardGenerator(
        model_name="Test Classifier",
        model_version="1.0.0",
        model_type="XGBoost",
        task_type="classification",
    )

    generator.add_training_details(
        n_samples=1000,
        n_features=20,
    )

    generator.add_performance_metrics(
        {"accuracy": 0.92, "f1_score": 0.90},
        dataset="validation",
    )

    card = generator.generate()

    # Check that key sections are present
    assert "Model Card: Test Classifier" in card
    assert "1.0.0" in card  # Version number
    assert "Model Details" in card
    assert "Training Data" in card
    assert "Performance Metrics" in card
    assert "accuracy" in card.lower()


def test_generate_complete_model_card():
    """Test generating a complete model card with all sections."""
    generator = ModelCardGenerator(
        model_name="Complete Model",
        model_version="2.0.0",
        model_type="XGBoost Classifier",
        task_type="classification",
    )

    # Add all possible information
    generator.add_training_details(n_samples=5000, n_features=30)
    generator.add_performance_metrics({"accuracy": 0.95}, dataset="validation")
    generator.add_feature_info(
        feature_names=["f1", "f2", "f3"],
        feature_importance={"f1": 0.5, "f2": 0.3, "f3": 0.2},
    )
    generator.add_intended_use(["Use case 1", "Use case 2"])
    generator.add_limitations(["Limitation 1", "Limitation 2"])
    generator.add_ethical_considerations(["Consideration 1"])
    generator.add_preprocessing_steps(["Step 1", "Step 2"])
    generator.add_hyperparameters({"max_depth": 5, "learning_rate": 0.1})

    card = generator.generate()

    # Verify all sections are present
    assert "Model Details" in card
    assert "Intended Use" in card
    assert "Training Data" in card
    assert "Performance Metrics" in card
    assert "Features" in card
    assert "Preprocessing Pipeline" in card
    assert "Hyperparameters" in card
    assert "Limitations" in card
    assert "Ethical Considerations" in card


def test_method_chaining():
    """Test that methods can be chained."""
    generator = ModelCardGenerator(model_name="Test Model")

    result = (
        generator.add_training_details(n_samples=1000, n_features=20)
        .add_performance_metrics({"accuracy": 0.9})
        .add_intended_use(["Test use case"])
    )

    # Should return self for chaining
    assert result is generator
    assert generator.training_details["n_samples"] == 1000
    assert "validation" in generator.performance_metrics
    assert len(generator.intended_use) == 1


def test_save_model_card(tmp_path):
    """Test saving model card to file."""
    generator = ModelCardGenerator(
        model_name="Save Test Model",
        model_version="1.0.0",
    )

    generator.add_training_details(n_samples=100, n_features=10)

    output_path = tmp_path / "model_card.md"
    saved_path = generator.save(output_path)

    assert saved_path.exists()
    assert saved_path == output_path

    # Read and verify content
    with open(saved_path, "r") as f:
        content = f.read()
        assert "Save Test Model" in content
        assert "1.0.0" in content  # Version number


def test_confusion_counts_render_as_integers_and_sections_are_separated():
    """Zero counts used to print as 0.0000 and headings ran into the list above."""
    generator = ModelCardGenerator(model_name="m", task_type="classification")
    generator.add_performance_metrics(
        {"precision": 0.0, "roc_auc": 0.73, "true_positives": 0.0, "true_negatives": 2251.0},
        dataset="holdout",
    )
    generator.add_performance_metrics({"roc_auc": 0.68}, dataset="walk-forward")
    card = generator.generate()

    assert "- **true_positives:** 0\n" in card
    assert "- **true_negatives:** 2,251" in card
    assert "- **precision:** 0.0000" in card
    assert "- **true_negatives:** 2,251\n\n### Walk-forward" in card
    assert "used for tuning" not in card


@pytest.mark.parametrize(
    ("strategy", "dataset"),
    [("walk_forward", "walk-forward"), ("purged_kfold", "purged k-fold")],
)
def test_tuning_note_is_next_to_fold_scores_only(strategy, dataset):
    card = ModelCardGenerator(model_name="run")
    card.add_training_details(n_samples=80, validation_info={"strategy": strategy})
    card.add_performance_metrics({"roc_auc": 0.6}, dataset="out-of-time holdout")
    card.add_performance_metrics({"roc_auc": 0.7}, dataset=dataset)

    performance = card.generate().split("## Performance Metrics\n")[1].split("\n## ")[0]
    holdout, folds = performance.split(f"### {dataset.capitalize()}\n")
    assert "optimistic" not in holdout
    assert "**roc_auc:** 0.6000" in holdout
    assert "used for tuning" in folds and "optimistic" in folds
    assert "out-of-time holdout" in folds
    assert "**roc_auc:** 0.7000" in folds


def test_model_card_distinguishes_missing_values_from_zero():
    card = ModelCardGenerator(model_name="test")
    card.add_training_details(n_samples=20, n_features=1)
    card.add_feature_info(feature_names=["income"])
    text = card.generate()
    assert "Training Duration" not in text
    assert "Categorical Features" not in text
    assert "Numerical Features" not in text

    card.add_training_details(n_samples=20, n_features=1, training_duration=0.0)
    card.add_feature_info(
        feature_names=["income"], categorical_features=[], numerical_features=["income"]
    )
    text = card.generate()
    assert "**Training Duration:** 0.00s" in text
    assert "**Input columns:** 1 (0 categorical, 1 numerical)" in text

    card.add_feature_info(feature_names=None, encoded=True, categorical_features=[])
    text = card.generate()
    assert "**Categorical Features:** 0" in text
    assert "Numerical Features" not in text
    assert "Input columns" not in text
    assert "Features after encoding" not in text


def test_default_limitations_are_available_on_a_standalone_card(tmp_path):
    generator = ModelCardGenerator(model_name="standalone")
    path = generator.save(tmp_path / "card.md")
    text = path.read_text()
    assert "## Limitations" in text
    assert "population or period" in text
    assert "probability calibration" in text
    assert "https://github.com/esploro-group/autoxgb/blob/main/docs/model-risk.md" in text
    assert "tuning scores" not in text


@pytest.mark.parametrize("strategy", ["walk_forward", "purged_kfold"])
def test_fold_limitations_preserve_supplied_notes(strategy):
    notes = ["Input coverage changed in March."]
    generator = ModelCardGenerator(model_name="run", task_type="regression")
    generator.add_training_details(n_samples=80, validation_info={"strategy": strategy})
    generator.add_limitations(notes)
    text = generator.generate()
    assert text.count(notes[0]) == 1
    assert "tuning scores" in text
    assert "probability calibration" not in text
    assert "model-risk.md" in text
    assert generator.generate() == text
    assert notes == ["Input coverage changed in March."]


def test_empty_notes_and_reused_validation_set():
    generator = ModelCardGenerator(model_name="run", task_type="regression")
    generator.add_limitations([])
    generator.add_training_details(
        n_samples=12, validation_info={"strategy": "random_holdout", "tuning": "holdout"}
    )
    assert "also used for tuning" in generator.generate()

    generator.add_training_details(
        n_samples=200, validation_info={"strategy": "random_holdout", "tuning": "inner_split"}
    )
    text = generator.generate()
    assert "population or period" in text
    assert "also used for tuning" not in text
    assert "tuning scores" not in text
    assert "probability calibration" not in text


def test_selection_and_fallback_caveats_follow_the_recorded_run():
    generator = ModelCardGenerator(model_name="run")
    info = {
        "strategy": "walk_forward",
        "tuning_metric": "roc_auc",
        "tuning_mean": 0.75,
        "pbo": {"probability": 0.0, "complete_trials": 10, "excluded_trials": 0, "blocks": 6},
        "early_stopping": {"cap": 50, "n_estimators": 50},
        "folds": [
            {
                "fold": 1,
                "train_end": "2023-10",
                "test_start": "2023-11",
                "test_end": "2023-12",
                "best_iteration": None,
                "early_stopping_fallback": "too short for a validation slice and gap",
            }
        ],
    }
    generator.add_training_details(n_samples=80, validation_info=info)
    limitations = generator.generate().split("## Limitations")[1]
    assert "within this search" in limitations
    assert "tree cap" in limitations

    generator.add_training_details(n_samples=80, validation_info={"pbo": {"probability": None}})
    text = generator.generate()
    assert "within this search" not in text
    assert "tree cap" not in text


@pytest.mark.parametrize("time_column", ["day", None])
def test_workspace_card_distinguishes_inputs_from_encoded_features(tmp_path, time_column):
    x = np.arange(120)
    frame = pd.DataFrame(
        {
            "income": 1000 + x,
            "region": np.array(["east", "north", "south", "west"])[x % 4],
            "label": x % 2,
        }
    )
    if time_column:
        frame[time_column] = pd.date_range("2020-01-01", periods=len(x))
    data = tmp_path / "credit.csv"
    frame.to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    meta = ws.train(data, "label", time_column=time_column, n_trials=1, n_splits=2)
    card = ws.model_card(meta["model_id"])["markdown"]
    encoded = len(ws.load_trainer(meta["model_id"]).feature_names)
    assert encoded > len(meta["input_columns"])
    assert f"**Input columns:** {len(frame.columns) - 1}" in card
    assert f"**Features after encoding:** {encoded}" in card
    assert "Number of Features" not in card and "Total Features" not in card
    if time_column:
        assert "**Time column:** `day`" in card
        assert "**Input features excluding time:** 2" in card
    else:
        assert "**Time column:**" not in card
        assert "Input features excluding time" not in card


def test_workspace_score_bands_use_the_final_holdout(tmp_path):
    # Only the last 20 rows belong to the holdout, with 4 positive labels.
    x = np.arange(100)
    labels = np.where(x < 80, x % 2 == 0, x % 5 == 0)
    df = pd.DataFrame({"day": x, "x": x % 5, "label": np.where(labels, "yes", "no")})
    data = tmp_path / "panel.csv"
    df.sample(frac=1, random_state=7).to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    meta = ws.train(data, "label", time_column="day", n_trials=1, n_splits=2)
    bands = meta["gains_table"]
    assert sum(row["count"] for row in bands) == 20
    assert sum(row["bads"] for row in bands) == 4

    path = ws.models_dir / meta["model_id"] / "meta.json"
    assert json.loads(path.read_text())["gains_table"] == bands
    card = ws.model_card(meta["model_id"])["markdown"]
    assert "**Saved format:** pickle" in card
    assert card.index("## Performance Metrics") < card.index("## Score bands (holdout)")
    assert "yes" in card.split("## Score bands (holdout)")[1].split("\n## ")[0]
    assert "Band KS" in card and "10 rows" in card

    # Cards saved before the table was introduced are still readable.
    del meta["gains_table"]
    path.write_text(json.dumps(meta))
    assert "Score bands" not in ws.model_card(meta["model_id"])["markdown"]


def test_workspace_score_bands_with_only_positives_in_holdout(tmp_path):
    x = np.arange(100)
    data = tmp_path / "one-class.csv"
    pd.DataFrame({"day": x, "x": x % 5, "y": np.where(x < 80, x % 2, 1)}).to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    meta = ws.train(data, "y", time_column="day", n_trials=1, n_splits=2)
    for row in meta["gains_table"]:
        assert row["ks"] is None and row["cum_goods_pct"] is None
        assert row["bad_rate"] == 1
    card = ws.model_card(meta["model_id"])["markdown"]
    assert "| 100.0% | N/A | N/A |" in card


@pytest.mark.parametrize("task", ["regression", "multiclass"])
def test_workspace_omits_score_bands_for_nonbinary_targets(tmp_path, task):
    x = np.arange(120)
    data = tmp_path / "data.csv"
    pd.DataFrame({"x": x, "y": x / 10 if task == "regression" else x % 3}).to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    meta = ws.train(data, "y", n_trials=1)
    assert "gains_table" not in meta
    assert "classification_threshold" not in meta["metrics"]
    assert "precision_at_1pct" not in meta["metrics"]
    assert "Score bands" not in ws.model_card(meta["model_id"])["markdown"]


def test_holdout_group_section_states_scope_and_suppression():
    from autoxgb.reporting.bias_analyzer import BiasAnalyzer

    frame = pd.DataFrame({"region": ["a"] * 3 + ["b"] * 3})
    labels = np.array([0, 1, 0, 0, 1, 1])
    summary = BiasAnalyzer(labels, labels, frame).holdout_report(min_group_size=3)
    card = ModelCardGenerator("test").add_bias_metrics({"summary": summary}).generate()
    assert "Holdout group metrics" in card
    assert "fewer than 3" in card
    assert "proxies" in card and "do not explain" in card
    assert "Good fairness" not in card and "overall_fairness_score" not in card


@pytest.mark.parametrize("periods", [9, 10])
def test_workspace_model_card_holdout_intervals_respect_period_boundary(tmp_path, periods):
    x = np.arange(periods * 5 * 4)
    frame = pd.DataFrame({"day": x // 4, "x": x % 5, "y": x % 2})
    data = tmp_path / "panel.csv"
    frame.sample(frac=1, random_state=7).to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    meta = ws.train(
        data,
        "y",
        time_column="day",
        split_by="period",
        n_trials=1,
        n_splits=2,
        random_seed=7,
        task="classification",
    )
    assert int(meta["validation"]["train_period"][-1]) < int(
        meta["validation"]["holdout_period"][0]
    )
    assert "holdout_intervals" not in meta["validation"]
    card = ws.model_card(meta["model_id"])["markdown"]
    assert f"**Holdout periods:** {periods}" in card
    assert "499/499 valid resamples; seed 7." in card if periods == 10 else "0/499" in card
    if periods == 9:
        assert "Intervals omitted:** Fewer than 10 distinct holdout periods." in card
        assert "(90% interval:" not in card
    else:
        assert card.count("(90% interval:") == 8
        assert "recalculated at 1%, 2% and 5%" in card


def test_calibration_section_shows_ece_and_mce_for_raw_and_calibrated_scores():
    # #379
    band = {"count": 50, "expected": 0.2, "observed": 0.3}
    calibration = {
        "method": "sigmoid",
        "rows": 1000,
        "raw": {"brier_score": 0.2, "ece": 0.1234, "mce": 0.2345, "bands": [band]},
        "calibrated": {"brier_score": 0.1, "ece": 0.0123, "mce": 0.0456, "bands": [band]},
    }
    card = ModelCardGenerator(model_name="calibrated")
    card.add_training_details(n_samples=100, validation_info={"calibration": calibration})
    text = card.generate()
    assert "### Raw probabilities (Brier score 0.200000, ECE 0.1234, MCE 0.2345)" in text
    assert "### Calibrated probabilities (Brier score 0.100000, ECE 0.0123, MCE 0.0456)" in text


def test_calibration_section_without_ece_shows_only_the_brier_score():
    # reports saved before #379 have no ece or mce
    calibration = {"method": None, "raw": {"brier_score": 0.2, "bands": []}}
    card = ModelCardGenerator(model_name="old")
    card.add_training_details(n_samples=100, validation_info={"calibration": calibration})
    assert "### Raw probabilities (Brier score 0.200000)" in card.generate()
