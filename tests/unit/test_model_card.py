"""Unit tests for ModelCardGenerator."""

from autoxgb.reporting.model_card import ModelCardGenerator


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
