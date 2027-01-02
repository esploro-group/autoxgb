"""Schema validation and data quality checks."""

import math
from itertools import islice
from typing import Any, Dict, Hashable, List, Optional, Self

import pandas as pd
from pydantic import BaseModel, Field, model_validator


class ColumnSchema(BaseModel):
    """Schema definition for a single column."""

    name: Hashable
    dtype: str
    nullable: bool = True
    unique: bool = False
    min_value: Optional[float] = Field(default=None, allow_inf_nan=False)
    max_value: Optional[float] = Field(default=None, allow_inf_nan=False)
    allowed_values: Optional[List[Any]] = None

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(
                f"min_value ({self.min_value}) must not be greater than max_value ({self.max_value})"
            )
        return self


class DataSchema(BaseModel):
    """Overall dataset schema."""

    columns: List[ColumnSchema]
    min_rows: int = Field(default=1, gt=0)
    max_rows: Optional[int] = Field(default=None, gt=0)
    allow_extra_columns: bool = True

    @model_validator(mode="after")
    def validate_row_bounds(self) -> Self:
        if self.max_rows is not None and self.max_rows < self.min_rows:
            raise ValueError(
                f"max_rows ({self.max_rows}) must not be less than min_rows ({self.min_rows})"
            )
        return self


class ValidationError(BaseModel):
    """A single validation error."""

    column: Optional[Hashable] = None
    error_type: str
    message: str
    severity: str = "error"  # error, warning


class SchemaValidator:
    """
    Validates datasets against defined schemas.

    Performs:
    - Type checking
    - Range validation
    - Missing value detection
    - Data quality reporting

    Example:
        >>> schema = validator.infer_schema(df)
        >>> is_valid = validator.validate(df)
        >>> report = validator.get_report()
    """

    def __init__(self, schema: Optional[DataSchema] = None, strict: bool = False) -> None:
        """
        Initialize the validator.

        Args:
            schema: Data schema to validate against
            strict: Whether to raise errors or just warn
        """
        self.schema = schema
        self.strict = strict
        self.validation_report: Optional[Dict[str, Any]] = None

    def validate(self, df: pd.DataFrame) -> bool:
        """
        Validate a dataframe against the schema.

        Args:
            df: DataFrame to validate

        Returns:
            is_valid: Whether the data passes validation
        """
        if self.schema is None:
            raise ValueError("No schema defined. Use infer_schema() first or provide a schema.")

        errors: List[ValidationError] = []
        warnings: List[ValidationError] = []

        # Check row count
        if len(df) < self.schema.min_rows:
            errors.append(
                ValidationError(
                    error_type="row_count",
                    message=f"DataFrame has {len(df)} rows, minimum required is {self.schema.min_rows}",
                )
            )

        if self.schema.max_rows is not None and len(df) > self.schema.max_rows:
            errors.append(
                ValidationError(
                    error_type="row_count",
                    message=f"DataFrame has {len(df)} rows, maximum allowed is {self.schema.max_rows}",
                )
            )

        # Check for required columns
        schema_cols = dict.fromkeys(col.name for col in self.schema.columns)
        df_cols = dict.fromkeys(df.columns)

        missing_cols = [name for name in schema_cols if name not in df_cols]
        if missing_cols:
            errors.append(
                ValidationError(
                    error_type="missing_columns",
                    message=f"Missing required columns: {missing_cols}",
                )
            )

        extra_cols = [name for name in df_cols if name not in schema_cols]
        if extra_cols and not self.schema.allow_extra_columns:
            errors.append(
                ValidationError(
                    error_type="extra_columns", message=f"Unexpected columns: {extra_cols}"
                )
            )

        # Validate each column
        for col_schema in self.schema.columns:
            if col_schema.name not in df.columns:
                continue

            col_errors, col_warnings = self._validate_column(df[col_schema.name], col_schema)
            errors.extend(col_errors)
            warnings.extend(col_warnings)

        # Build validation report
        is_valid = len(errors) == 0
        self.validation_report = {
            "is_valid": is_valid,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "errors": [e.model_dump() for e in errors],
            "warnings": [w.model_dump() for w in warnings],
            "row_count": len(df),
            "column_count": len(df.columns),
        }

        if self.strict and not is_valid:
            raise ValueError(f"Validation failed with {len(errors)} errors: {errors[0].message}")

        return is_valid

    def _validate_column(
        self, series: pd.Series, schema: ColumnSchema
    ) -> tuple[List[ValidationError], List[ValidationError]]:
        """Validate a single column against its schema."""
        errors: List[ValidationError] = []
        warnings: List[ValidationError] = []

        # Check nullability
        null_count = series.isnull().sum()
        if not schema.nullable and null_count > 0:
            errors.append(
                ValidationError(
                    column=schema.name,
                    error_type="null_values",
                    message=f"Column '{schema.name}' has {null_count} null values but is not nullable",
                )
            )

        # Check uniqueness (nulls are governed by nullable, not unique,
        # matching infer_schema, which decides uniqueness on non-null values)
        if schema.unique:
            duplicate_count = series.dropna().duplicated().sum()
            if duplicate_count > 0:
                errors.append(
                    ValidationError(
                        column=schema.name,
                        error_type="duplicates",
                        message=f"Column '{schema.name}' has {duplicate_count} duplicate values but must be unique",
                    )
                )

        # Check dtype (basic compatibility)
        actual_dtype = str(series.dtype)
        expected_dtype = schema.dtype

        dtype_compatible = self._check_dtype_compatibility(actual_dtype, expected_dtype)
        if not dtype_compatible:
            warnings.append(
                ValidationError(
                    column=schema.name,
                    error_type="dtype_mismatch",
                    message=f"Column '{schema.name}' has dtype '{actual_dtype}', expected '{expected_dtype}'",
                    severity="warning",
                )
            )

        # Check range for numeric columns
        if schema.min_value is not None and pd.api.types.is_numeric_dtype(series):
            min_val = series.min()
            if pd.notna(min_val) and min_val < schema.min_value:
                errors.append(
                    ValidationError(
                        column=schema.name,
                        error_type="range_violation",
                        message=f"Column '{schema.name}' has minimum value {min_val}, below allowed {schema.min_value}",
                    )
                )

        if schema.max_value is not None and pd.api.types.is_numeric_dtype(series):
            max_val = series.max()
            if pd.notna(max_val) and max_val > schema.max_value:
                errors.append(
                    ValidationError(
                        column=schema.name,
                        error_type="range_violation",
                        message=f"Column '{schema.name}' has maximum value {max_val}, above allowed {schema.max_value}",
                    )
                )

        # Check allowed values
        if schema.allowed_values is not None:
            allowed = set(schema.allowed_values)
            invalid_vals = (value for value in series.dropna().unique() if value not in allowed)
            sample = list(islice(invalid_vals, 5))
            if sample:
                errors.append(
                    ValidationError(
                        column=schema.name,
                        error_type="invalid_values",
                        message=f"Column '{schema.name}' has invalid values: {sample}",
                    )
                )

        return errors, warnings

    def _check_dtype_compatibility(self, actual: str, expected: str) -> bool:
        """Check if actual dtype is compatible with expected."""
        # Mapping of compatible types
        numeric_types = {"int64", "int32", "float64", "float32", "int", "float"}
        string_types = {"object", "string", "str"}
        bool_types = {"bool", "boolean"}

        actual_lower = actual.lower()
        expected_lower = expected.lower()

        if actual_lower == expected_lower:
            return True

        # Check type families
        if any(t in actual_lower for t in ["int", "float"]) and expected_lower in numeric_types:
            return True
        if actual_lower in string_types and expected_lower in string_types:
            return True
        if actual_lower in bool_types and expected_lower in bool_types:
            return True
        if any(t in actual_lower for t in ["datetime"]) and any(
            t in expected_lower for t in ["datetime"]
        ):
            return True

        return False

    def infer_schema(self, df: pd.DataFrame) -> DataSchema:
        """
        Automatically infer schema from a dataframe.

        Args:
            df: DataFrame to analyze

        Returns:
            schema: Inferred data schema
        """
        columns = []

        for col_name in df.columns:
            series = df[col_name]

            # Infer dtype
            dtype = str(series.dtype)

            # Infer nullability
            nullable = series.isnull().any()

            # Infer uniqueness (only for non-numeric identifier-like columns)
            non_null = series.dropna()
            is_numeric = pd.api.types.is_numeric_dtype(series)
            unique = (
                not is_numeric and len(non_null) == non_null.nunique()
                if len(non_null) > 0
                else False
            )

            # Infer range for numeric columns
            min_value = None
            max_value = None
            if is_numeric:
                minimum = series.min()
                maximum = series.max()
                if pd.notna(minimum) and math.isfinite(float(minimum)):
                    min_value = float(minimum)
                if pd.notna(maximum) and math.isfinite(float(maximum)):
                    max_value = float(maximum)

            # Infer allowed values for categorical columns
            allowed_values = None
            if (
                pd.api.types.is_object_dtype(series)
                or pd.api.types.is_string_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)
            ):
                n_unique = series.nunique()
                # Only set allowed values for low-cardinality columns
                if n_unique <= 50:
                    allowed_values = series.dropna().unique().tolist()

            columns.append(
                ColumnSchema(
                    name=col_name,
                    dtype=dtype,
                    nullable=nullable,
                    unique=unique,
                    min_value=min_value,
                    max_value=max_value,
                    allowed_values=allowed_values,
                )
            )

        schema = DataSchema(
            columns=columns,
            min_rows=1,
            max_rows=None,
            allow_extra_columns=True,
        )

        self.schema = schema
        return schema

    def get_report(self) -> Dict[str, Any]:
        """Get the validation report from the last validation run."""
        if self.validation_report is None:
            raise ValueError("No validation has been run yet")
        return self.validation_report
