"""Tests for SchemaValidator."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from autoxgb.preprocessing.validator import ColumnSchema, DataSchema, SchemaValidator

SAMPLE_CSV = Path(__file__).resolve().parents[2] / "examples" / "sample_classification.csv"


def _sample_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


class TestSchemaValidator:
    def test_validate_without_schema_raises(self):
        validator = SchemaValidator()
        with pytest.raises(ValueError, match="No schema defined"):
            validator.validate(_sample_df())

    def test_inferred_schema_validates_same_file(self):
        df = _sample_df()
        validator = SchemaValidator()
        validator.infer_schema(df)

        assert validator.validate(df) is True
        assert validator.get_report()["errors"] == []

    def test_null_value_fails_validation(self):
        df = _sample_df()
        validator = SchemaValidator()
        validator.infer_schema(df)

        bad = df.copy()
        bad.loc[0, "age"] = None
        assert validator.validate(bad) is False
        assert validator.get_report()["errors"][0]["error_type"] == "null_values"

    def test_range_violation_fails_validation(self):
        df = _sample_df()
        validator = SchemaValidator()
        validator.infer_schema(df)

        bad = df.copy()
        bad.loc[0, "credit_score"] = 10000
        assert validator.validate(bad) is False
        assert any(e["error_type"] == "range_violation" for e in validator.get_report()["errors"])

    def test_missing_column_fails_validation(self):
        df = _sample_df()
        validator = SchemaValidator()
        validator.infer_schema(df)

        bad = df.drop(columns=["income"])
        assert validator.validate(bad) is False
        assert any(
            "Missing required columns: ['income']" in e["message"]
            for e in validator.get_report()["errors"]
        )

    def test_missing_and_extra_columns_follow_schema_and_data_order(self):
        schema = DataSchema(
            columns=[ColumnSchema(name=name, dtype="int64") for name in ["z", 3, "a"]],
            allow_extra_columns=False,
        )
        validator = SchemaValidator(schema)
        df = pd.DataFrame({"y": [1], 2: [2], "b": [3]})

        assert validator.validate(df) is False
        assert [e["message"] for e in validator.get_report()["errors"]] == [
            "Missing required columns: ['z', 3, 'a']",
            "Unexpected columns: ['y', 2, 'b']",
        ]

    def test_extra_column_allowed_for_inferred_schema(self):
        df = _sample_df()
        validator = SchemaValidator()
        validator.infer_schema(df)

        with_extra = df.copy()
        with_extra["extra_col"] = 1
        assert validator.validate(with_extra) is True

    def test_invalid_categorical_value_fails_validation(self):
        train = pd.DataFrame({"region": ["north", "south", "north"]})
        validator = SchemaValidator()
        validator.infer_schema(train)

        bad = pd.DataFrame({"region": ["east"]})
        assert validator.validate(bad) is False
        assert validator.get_report()["errors"][0]["error_type"] == "invalid_values"

    def test_invalid_values_show_first_five_distinct_values_in_data_order(self):
        validator = SchemaValidator()
        validator.infer_schema(pd.DataFrame({"region": ["north", "south", "north"]}))
        df = pd.DataFrame({"region": ["z", "north", "a", "z", "d", "b", "c", "e"]})

        assert validator.validate(df) is False
        assert validator.get_report()["errors"][0]["message"] == (
            "Column 'region' has invalid values: ['z', 'a', 'd', 'b', 'c']"
        )

    @pytest.mark.parametrize("dtype", ["object", "string", "category"])
    def test_unseen_category_fails_for_every_text_dtype(self, dtype):
        train = pd.DataFrame({"region": ["north", "south", "north"]}).astype(dtype)
        validator = SchemaValidator()
        schema = validator.infer_schema(train)
        assert schema.columns[0].allowed_values == ["north", "south"]
        assert validator.validate(train) is True

        bad = pd.DataFrame({"region": ["north", "mars"]}).astype(dtype)
        assert validator.validate(bad) is False
        assert [e["error_type"] for e in validator.get_report()["errors"]] == ["invalid_values"]

    def test_string_column_with_missing_value_infers_plain_allowed_values(self):
        train = pd.DataFrame({"region": ["north", None, "south", "north"]}, dtype="string")
        validator = SchemaValidator()
        schema = validator.infer_schema(train)

        allowed = schema.columns[0].allowed_values
        assert allowed == ["north", "south"]
        assert all(type(value) is str for value in allowed)
        assert DataSchema.model_validate_json(schema.model_dump_json()) == schema
        assert validator.validate(train) is True

    def test_object_schema_validates_same_data_as_string(self):
        train = pd.DataFrame({"region": ["north", "south", "north"]}, dtype="object")
        validator = SchemaValidator()
        validator.infer_schema(train)

        assert validator.validate(train.astype("string")) is True
        assert validator.get_report()["errors"] == []

    def test_strict_mode_raises_on_error(self):
        df = _sample_df()
        validator = SchemaValidator(strict=True)
        validator.infer_schema(df)

        bad = df.drop(columns=["income"])
        with pytest.raises(ValueError, match="Validation failed"):
            validator.validate(bad)

    def test_numeric_columns_not_marked_unique_while_string_ids_are(self):
        df = _sample_df()
        validator = SchemaValidator()
        schema = validator.infer_schema(df)

        age_schema = next(c for c in schema.columns if c.name == "age")
        assert age_schema.unique is False

        two_same_age = df.iloc[:2].copy()
        two_same_age["age"] = 30
        assert validator.validate(two_same_age) is True

        id_df = pd.DataFrame({"user_id": ["u1", "u2", "u3"], "score": [10, 20, 30]})
        id_schema = validator.infer_schema(id_df)
        assert next(c for c in id_schema.columns if c.name == "user_id").unique is True
        assert next(c for c in id_schema.columns if c.name == "score").unique is False

    def test_repeated_nulls_in_unique_nullable_column_are_not_duplicates(self):
        df = pd.DataFrame({"id": ["a", "b", None, None], "v": [1, 2, 3, 4]})
        validator = SchemaValidator()
        schema = validator.infer_schema(df)
        id_schema = next(c for c in schema.columns if c.name == "id")
        assert id_schema.unique is True
        assert id_schema.nullable is True

        assert validator.validate(df) is True
        assert validator.get_report()["errors"] == []

    def test_real_duplicate_in_unique_nullable_column_still_fails(self):
        df = pd.DataFrame({"id": ["a", "b", None, None], "v": [1, 2, 3, 4]})
        validator = SchemaValidator()
        validator.infer_schema(df)

        bad = pd.DataFrame({"id": ["a", "a", None, None], "v": [1, 2, 3, 4]})
        assert validator.validate(bad) is False
        errors = validator.get_report()["errors"]
        assert len(errors) == 1
        assert errors[0]["error_type"] == "duplicates"
        assert "1 duplicate values" in errors[0]["message"]


class TestSchemaNonStringColumnNames:
    def test_infer_schema_accepts_integer_column_names(self):
        df = pd.DataFrame(np.arange(6).reshape(3, 2))

        validator = SchemaValidator()
        schema = validator.infer_schema(df)

        assert [c.name for c in schema.columns] == [0, 1]
        assert validator.validate(df) is True

    def test_mixed_column_labels_round_trip(self):
        df = pd.DataFrame({0: [1, 2, 3], "region": ["north", "south", "north"]})

        validator = SchemaValidator()
        schema = validator.infer_schema(df)

        assert [c.name for c in schema.columns] == [0, "region"]
        assert validator.validate(df) is True

    def test_missing_integer_column_is_named_in_the_error(self):
        df = pd.DataFrame({0: [1, 2, 3], 1: ["a", "b", "c"]})
        validator = SchemaValidator()
        validator.infer_schema(df)

        assert validator.validate(df.drop(columns=[0])) is False
        errors = validator.get_report()["errors"]
        assert any(e["error_type"] == "missing_columns" and "0" in e["message"] for e in errors)


class TestSchemaBounds:
    def test_reversed_column_bounds_raise(self):
        with pytest.raises(ValidationError, match="min_value .*max_value"):
            ColumnSchema(name="x", dtype="float64", min_value=10, max_value=5)

    def test_equal_column_bounds_are_valid(self):
        schema = ColumnSchema(name="x", dtype="float64", min_value=5, max_value=5)
        assert schema.min_value == schema.max_value == 5

    @pytest.mark.parametrize("field", ["min_value", "max_value"])
    @pytest.mark.parametrize("bound", [float("nan"), float("inf"), float("-inf")])
    def test_nonfinite_column_bounds_raise(self, field, bound):
        with pytest.raises(ValidationError, match=field):
            ColumnSchema(name="x", dtype="float64", **{field: bound})

    @pytest.mark.parametrize("max_rows", [0, -1, 9])
    def test_invalid_row_bounds_raise(self, max_rows):
        with pytest.raises(ValidationError, match="max_rows"):
            DataSchema(columns=[], min_rows=10, max_rows=max_rows)

    def test_equal_and_unbounded_row_limits_are_valid(self):
        assert DataSchema(columns=[], min_rows=10, max_rows=10).max_rows == 10
        assert DataSchema(columns=[], min_rows=10).max_rows is None

    @pytest.mark.parametrize(
        ("values", "minimum", "maximum"),
        [
            ([1.0, float("inf")], 1.0, None),
            ([float("-inf"), 5.0], None, 5.0),
            ([float("-inf"), float("inf")], None, None),
            ([float("nan"), float("nan")], None, None),
            ([2.0, 2.0], 2.0, 2.0),
        ],
    )
    def test_inferred_bounds_are_finite_or_none(self, values, minimum, maximum):
        df = pd.DataFrame({"x": values})
        validator = SchemaValidator()
        column = validator.infer_schema(df).columns[0]
        assert column.min_value == minimum
        assert column.max_value == maximum
        assert validator.validate(df) is True
