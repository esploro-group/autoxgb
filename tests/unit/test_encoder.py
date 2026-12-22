"""Unit tests for AutoEncoder."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.preprocessing.encoder import AutoEncoder


@pytest.mark.parametrize(
    "argument, value, allowed",
    [
        ("categorical_strategy", "one-hot", ("auto", "onehot", "target", "label")),
        ("numerical_strategy", "min-max", ("standard", "minmax", "robust")),
    ],
)
def test_rejects_unknown_strategy(argument, value, allowed):
    with pytest.raises(ValueError, match=argument) as exc:
        AutoEncoder(**{argument: value})
    for choice in allowed:
        assert choice in str(exc.value)


@pytest.mark.parametrize("argument", ["categorical_strategy", "numerical_strategy"])
def test_fit_rejects_unknown_strategy_after_set_params(argument):
    encoder = AutoEncoder().set_params(**{argument: "invalid"})
    with pytest.raises(ValueError, match=argument):
        encoder.fit(pd.DataFrame({"city": ["A", "B"], "price": [1.0, 2.0]}))


@pytest.mark.parametrize("categorical", ["auto", "onehot", "target", "label"])
@pytest.mark.parametrize("numerical", ["standard", "minmax", "robust"])
def test_accepts_valid_strategies(categorical, numerical):
    encoder = AutoEncoder(categorical_strategy=categorical, numerical_strategy=numerical)
    assert encoder.categorical_strategy == categorical
    assert encoder.numerical_strategy == numerical


_INVALID_MAX_CATEGORIES = [0, -1, 2.5, "50", True, None, np.bool_(True)]


@pytest.mark.parametrize("value", _INVALID_MAX_CATEGORIES)
def test_rejects_invalid_max_categories(value):
    with pytest.raises(ValueError, match="max_categories"):
        AutoEncoder(max_categories=value)


@pytest.mark.parametrize("value", _INVALID_MAX_CATEGORIES)
def test_fit_rejects_invalid_max_categories_after_set_params(value):
    encoder = AutoEncoder().set_params(max_categories=value)
    with pytest.raises(ValueError, match="max_categories"):
        encoder.fit(pd.DataFrame({"city": ["A", "B"]}))


@pytest.mark.parametrize("value, expected", [(1, "target"), (np.int64(5), "onehot")])
def test_accepts_positive_integer_max_categories(value, expected):
    encoder = AutoEncoder(max_categories=value)
    encoder.fit(pd.DataFrame({"city": ["A", "B"]}), pd.Series([0, 1]))
    assert encoder.encoders_["city"]["type"] == expected


def test_target_without_y_preserves_label_encoding():
    encoder = AutoEncoder(categorical_strategy="target")
    encoded = encoder.fit_transform(pd.DataFrame({"city": ["B", "A", "B"]}))
    assert encoded["city"].tolist() == [1, 0, 1]


def test_autoencoder_fit_transform(sample_classification_data):
    """Test basic fit_transform functionality."""
    df = sample_classification_data
    X = df.drop("target", axis=1)
    y = df["target"]

    encoder = AutoEncoder()
    X_encoded = encoder.fit_transform(X, y)

    assert X_encoded is not None
    assert len(X_encoded) == len(X)
    assert encoder.categorical_cols_ is not None
    assert encoder.numerical_cols_ is not None


def test_autoencoder_detects_categorical_columns():
    """Test that categorical columns are detected correctly."""
    df = pd.DataFrame(
        {
            "cat_1": ["A", "B", "C", "A", "B"],
            "cat_2": ["X", "Y", "X", "Y", "X"],
            "num_1": [1.5, 2.3, 3.1, 4.2, 5.0],
            "num_2": [10, 20, 30, 40, 50],
        }
    )

    encoder = AutoEncoder()
    encoder.fit(df)

    assert "cat_1" in encoder.categorical_cols_
    assert "cat_2" in encoder.categorical_cols_
    assert "num_1" in encoder.numerical_cols_
    assert "num_2" in encoder.numerical_cols_


@pytest.mark.parametrize(
    "dtype",
    ["int64", "int32", "int16", "int8", "uint8", "Int64", "float64", "float32", "Float64"],
)
def test_low_cardinality_numeric_columns_are_categorical_for_every_dtype(dtype):
    """The same values classify the same however the column is stored."""
    values = np.arange(300) % 3
    df = pd.DataFrame({"x": pd.Series(values).astype(dtype), "n": np.arange(300.0)})

    encoder = AutoEncoder()
    encoder.fit(df)

    assert "x" in encoder.categorical_cols_
    assert "n" in encoder.numerical_cols_


def test_high_cardinality_int8_column_is_numerical():
    """A narrow integer dtype does not make a high-cardinality column categorical."""
    df = pd.DataFrame({"x": pd.Series(np.arange(300) % 120).astype("int8")})

    encoder = AutoEncoder()
    encoder.fit(df)

    assert "x" in encoder.numerical_cols_


def test_bool_column_stays_numerical():
    """bool is numeric to pandas but keeps its existing numerical treatment."""
    df = pd.DataFrame({"flag": [True, False] * 150})

    encoder = AutoEncoder()
    encoder.fit(df)

    assert "flag" in encoder.numerical_cols_


def test_autoencoder_handles_missing_values():
    """Test missing value imputation."""
    df = pd.DataFrame(
        {
            "cat": ["A", "B", None, "A", "B"],
            "num": [1.0, 2.0, np.nan, 4.0, 5.0],
        }
    )

    encoder = AutoEncoder(handle_missing=True)
    X_encoded = encoder.fit_transform(df)

    # No missing values should remain
    assert not X_encoded.isnull().any().any()


def test_categorical_missing_values_use_training_mode():
    train = pd.DataFrame({"cat": ["A", "B", np.nan, "A"]})
    encoder = AutoEncoder()
    encoded = encoder.fit_transform(train)
    with_none = AutoEncoder().fit_transform(pd.DataFrame({"cat": ["A", "B", None, "A"]}))

    pd.testing.assert_frame_equal(encoded, with_none)
    assert encoded.sum().to_dict() == {"cat_A": 3, "cat_B": 1}

    # B is most frequent in this batch, but missing rows must still map to A.
    batch = pd.DataFrame({"cat": [None, np.nan, "B", "B"]})
    expected = pd.DataFrame({"cat_A": [1.0, 1.0, 0.0, 0.0], "cat_B": [0.0, 0.0, 1.0, 1.0]})
    pd.testing.assert_frame_equal(encoder.transform(batch), expected)


def test_all_missing_categorical_column_is_retained():
    train = pd.DataFrame({"cat": [None, np.nan]}, dtype=object)
    encoder = AutoEncoder()
    encoded = encoder.fit_transform(train)

    assert encoded.shape == (2, 1)
    assert (encoded.iloc[:, 0] == 1).all()
    pd.testing.assert_frame_equal(encoder.transform(train), encoded)


def test_label_encoder_fits_only_imputed_categories():
    train = pd.DataFrame({"cat": ["A", "B", None, np.nan, "A"]})
    encoder = AutoEncoder(categorical_strategy="label")
    encoded = encoder.fit_transform(train)

    assert encoder.encoders_["cat"]["encoder"].classes_.tolist() == ["A", "B"]
    assert encoded["cat"].tolist() == [0, 1, 0, 0, 0]


def test_target_encoder_includes_imputed_rows_in_training_mean():
    train = pd.DataFrame({"cat": ["A", "B", np.nan, "A"]})
    y = pd.Series([0, 5, 3, 0], name="target")
    encoder = AutoEncoder(categorical_strategy="target")

    encoded = encoder.fit_transform(train, y)

    assert encoded["cat"].tolist() == [1.0, 5.0, 1.0, 1.0]


def test_autoencoder_onehot_encoding():
    """Test one-hot encoding strategy."""
    df = pd.DataFrame(
        {
            "category": ["A", "B", "C", "A", "B"] * 20,
            "value": list(range(100)),
        }
    )

    encoder = AutoEncoder(categorical_strategy="onehot")
    X_encoded = encoder.fit_transform(df)

    # Should have one-hot encoded columns
    assert X_encoded.shape[1] > df.shape[1]
    # Check for one-hot column names
    assert any("category_" in col for col in X_encoded.columns)


def test_autoencoder_transform_unseen_data():
    """Test transforming data with unseen categories."""
    df_train = pd.DataFrame(
        {
            "cat": ["A", "B", "A", "B"],
            "num": [1, 2, 3, 4],
        }
    )

    df_test = pd.DataFrame(
        {
            "cat": ["A", "C"],  # C is unseen
            "num": [5, 6],
        }
    )

    encoder = AutoEncoder(categorical_strategy="onehot")
    encoder.fit(df_train)
    X_test_encoded = encoder.transform(df_test)

    # Should not raise an error
    assert X_test_encoded is not None
    assert len(X_test_encoded) == len(df_test)


def test_transform_lists_all_missing_inputs():
    frame = pd.DataFrame({"city": ["A", "B"], "age": [20, 30], "amount": [1.0, 2.0]})
    encoder = AutoEncoder().fit(frame)

    with pytest.raises(ValueError) as exc:
        encoder.transform(frame[["amount"]])
    assert str(exc.value) == "Missing model inputs: ['age', 'city']"


def test_transform_ignores_extra_columns():
    frame = pd.DataFrame({"city": ["A", "B"], "age": [20, 30]})
    encoder = AutoEncoder().fit(frame)

    expected = encoder.transform(frame)
    pd.testing.assert_frame_equal(encoder.transform(frame.assign(extra=1)), expected)


def test_autoencoder_scaling_strategies():
    """Test different numerical scaling strategies."""
    df = pd.DataFrame(
        {
            "num": [1, 2, 3, 100, 200],
        }
    )

    # Test standard scaling
    encoder_std = AutoEncoder(numerical_strategy="standard")
    X_std = encoder_std.fit_transform(df)
    assert X_std["num"].mean() == pytest.approx(0.0, abs=1e-10)

    # Test minmax scaling
    encoder_minmax = AutoEncoder(numerical_strategy="minmax")
    X_minmax = encoder_minmax.fit_transform(df)
    assert X_minmax["num"].min() >= 0.0
    assert X_minmax["num"].max() <= 1.0

    # Test robust scaling
    encoder_robust = AutoEncoder(numerical_strategy="robust")
    X_robust = encoder_robust.fit_transform(df)
    assert X_robust is not None
