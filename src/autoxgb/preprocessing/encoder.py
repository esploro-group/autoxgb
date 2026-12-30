"""Automated encoding for categorical and numerical features."""

from collections.abc import Collection
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

_CATEGORICAL_STRATEGIES = ("auto", "onehot", "target", "label")
_SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


class AutoEncoder(BaseEstimator, TransformerMixin):
    """
    Automated feature encoding for tabular data.

    Handles:
    - Categorical encoding (target encoding, one-hot, etc.)
    - Numerical scaling
    - Missing value imputation
    - Feature type detection
    """

    def __init__(
        self,
        categorical_strategy: str = "auto",
        numerical_strategy: str = "standard",
        handle_missing: bool = True,
        max_categories: int = 50,
    ) -> None:
        """
        Initialize the AutoEncoder.

        Args:
            categorical_strategy: Categorical encoding ('auto', 'onehot', 'target', 'label')
            numerical_strategy: Strategy for numerical scaling ('standard', 'minmax', 'robust')
            handle_missing: Whether to handle missing values
            max_categories: Maximum categories before switching to target encoding
        """
        self.categorical_strategy = categorical_strategy
        self.numerical_strategy = numerical_strategy
        self.handle_missing = handle_missing
        self.max_categories = max_categories
        self._validate_strategies()

        self.encoders_: Dict[str, Any] = {}
        self.scalers_: Dict[str, Any] = {}
        self.imputers_: Dict[str, Any] = {}
        self.feature_names_: List[str] = []
        self.categorical_cols_: List[str] = []
        self.numerical_cols_: List[str] = []
        # col -> {"mapping": {category: mean target}, "global_mean": float}
        self.target_encoding_map_: Dict[str, Dict[str, Any]] = {}

    def _validate_strategies(self) -> None:
        categorical = self.categorical_strategy
        numerical = self.numerical_strategy
        if not isinstance(categorical, str) or categorical not in _CATEGORICAL_STRATEGIES:
            raise ValueError(
                f"categorical_strategy must be one of {_CATEGORICAL_STRATEGIES}, got {categorical!r}"
            )
        if not isinstance(numerical, str) or numerical not in _SCALERS:
            raise ValueError(
                f"numerical_strategy must be one of {tuple(_SCALERS)}, got {numerical!r}"
            )
        if (
            isinstance(self.max_categories, bool)
            or not isinstance(self.max_categories, (int, np.integer))
            or self.max_categories < 1
        ):
            raise ValueError(f"max_categories must be an integer >= 1, got {self.max_categories!r}")

    def _detect_column_types(self, X: pd.DataFrame) -> None:
        """Detect categorical vs numerical columns."""
        self.categorical_cols_ = []
        self.numerical_cols_ = []

        for col in X.columns:
            dtype = X[col].dtype
            if (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)
            ):
                self.categorical_cols_.append(col)
            elif pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
                # Check if it's actually categorical (small number of unique values)
                n_unique = X[col].nunique()
                if n_unique < 10 and n_unique < len(X) * 0.05:
                    self.categorical_cols_.append(col)
                else:
                    self.numerical_cols_.append(col)
            else:
                self.numerical_cols_.append(col)

    def _fit_target_encoding(self, X: pd.DataFrame, y: pd.Series, col: str) -> None:
        """Fit target encoding for a categorical column."""
        # Calculate mean target value for each category
        encoding_map = X.groupby(col)[y.name].mean().to_dict() if y.name in X.columns else {}  # type: ignore[call-overload]  # pandas-stubs: Series.name is Hashable

        if not encoding_map:
            # If y is a separate series, combine temporarily
            temp_df = X[[col]].copy()
            temp_df["__target__"] = y.values
            encoding_map = temp_df.groupby(col)["__target__"].mean().to_dict()

        # Store global mean for unseen categories
        global_mean = y.mean()
        self.target_encoding_map_[col] = {
            "mapping": encoding_map,
            "global_mean": global_mean,
        }

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "AutoEncoder":
        """
        Fit the encoder on training data.

        Args:
            X: Training features
            y: Training target (needed for target encoding)

        Returns:
            self: Fitted encoder
        """
        # Scikit-learn's set_params can change strategies after construction.
        self._validate_strategies()
        X = X.copy()

        # Detect column types
        self._detect_column_types(X)

        # Fit imputers for missing values
        if self.handle_missing:
            for col in self.categorical_cols_:
                # pd.NA makes the imputer recognise both None and NaN in object columns.
                imputer = SimpleImputer(
                    strategy="most_frequent", missing_values=pd.NA, keep_empty_features=True
                )
                X[col] = np.asarray(imputer.fit_transform(X[[col]])).ravel()
                self.imputers_[col] = imputer

            for col in self.numerical_cols_:
                imputer = SimpleImputer(strategy="mean")
                imputer.fit(X[[col]])
                self.imputers_[col] = imputer

        # Fit encoders for categorical columns
        for col in self.categorical_cols_:
            n_unique = X[col].nunique()

            # Decide encoding strategy
            if self.categorical_strategy == "auto":
                if n_unique <= self.max_categories:
                    strategy = "onehot"
                else:
                    strategy = "target" if y is not None else "label"
            else:
                strategy = self.categorical_strategy

            if strategy == "onehot":
                encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                encoder.fit(X[[col]])
                self.encoders_[col] = {"type": "onehot", "encoder": encoder}
            elif strategy == "target" and y is not None:
                self._fit_target_encoding(X, y, col)
                self.encoders_[col] = {"type": "target"}
            elif strategy == "label" or (strategy == "target" and y is None):
                encoder = LabelEncoder()
                encoder.fit(X[col].astype(str))
                self.encoders_[col] = {"type": "label", "encoder": encoder}

        # Fit scalers for numerical columns
        if self.numerical_cols_:
            scaler_class = _SCALERS[self.numerical_strategy]
            for col in self.numerical_cols_:
                scaler = scaler_class()
                scaler.fit(X[[col]])
                self.scalers_[col] = scaler

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted encoders.

        Args:
            X: Features to transform

        Returns:
            X_transformed: Encoded features

        Raises:
            ValueError: If the encoder is unfitted or any fitted columns are absent.
        """
        if not self.encoders_ and not self.scalers_:
            raise ValueError("Encoder not fitted. Call fit() first.")

        required = self.numerical_cols_ + self.categorical_cols_
        missing = [col for col in required if col not in X.columns]
        if missing:
            raise ValueError(f"Missing model inputs: {missing}")

        X = X.copy()
        result_parts = []

        # Handle missing values
        if self.handle_missing:
            for col in required:
                if col in self.imputers_:
                    X[col] = np.asarray(self.imputers_[col].transform(X[[col]])).ravel()

        # Transform categorical columns
        for col in self.categorical_cols_:
            encoder_info = self.encoders_.get(col)
            if not encoder_info:
                continue

            if encoder_info["type"] == "onehot":
                encoded = encoder_info["encoder"].transform(X[[col]])
                feature_names = encoder_info["encoder"].get_feature_names_out([col])
                encoded_df = pd.DataFrame(encoded, columns=feature_names, index=X.index)
                result_parts.append(encoded_df)
            elif encoder_info["type"] == "target":
                mapping_info = self.target_encoding_map_[col]
                encoded = X[col].map(mapping_info["mapping"]).fillna(mapping_info["global_mean"])
                result_parts.append(pd.DataFrame({col: encoded}, index=X.index))
            elif encoder_info["type"] == "label":
                # Handle unseen labels
                classes = encoder_info["encoder"].classes_
                mapping = {c: i for i, c in enumerate(classes)}
                encoded = X[col].astype(str).map(mapping).fillna(-1).astype(int)
                result_parts.append(pd.DataFrame({col: encoded}, index=X.index))

        # Transform numerical columns
        for col in self.numerical_cols_:
            scaler = self.scalers_.get(col)
            if scaler:
                scaled = scaler.transform(X[[col]])
                result_parts.append(pd.DataFrame({col: scaled.ravel()}, index=X.index))

        # Combine all transformed features
        if result_parts:
            X_transformed = pd.concat(result_parts, axis=1)
            self.feature_names_ = list(X_transformed.columns)
            return X_transformed
        else:
            return pd.DataFrame(index=X.index)

    def encoded_feature_map(self) -> Dict[str, str]:
        """Map each encoded output column name back to its input column name."""
        if not self.encoders_ and not self.scalers_:
            raise ValueError("Encoder not fitted. Call fit() first.")
        mapping: Dict[str, str] = {}
        for col in self.categorical_cols_:
            encoder_info = self.encoders_.get(col)
            if not encoder_info:
                continue
            if encoder_info["type"] == "onehot":
                for name in encoder_info["encoder"].get_feature_names_out([col]):
                    mapping[str(name)] = col
            else:
                mapping[col] = col
        for col in self.numerical_cols_:
            if col in self.scalers_:
                mapping[col] = col
        return mapping

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        *,
        require_numeric: Collection[str] = (),
    ) -> pd.DataFrame:
        """Fit and transform, checking any names that must survive as single numeric columns."""
        for name in require_numeric:
            if name not in X:
                raise ValueError(f"Constrained feature {name!r} not found in training columns")
            if not X.columns.is_unique and list(X.columns).count(name) != 1:
                raise ValueError(f"Ambiguous constrained feature {name!r}")
        encoded = self.fit(X, y).transform(X)
        for name in require_numeric:
            if name not in self.numerical_cols_ or self.feature_names_.count(name) != 1:
                raise ValueError(
                    f"Constrained feature {name!r} must be a single numeric column in every "
                    "training window. Categorical and one-hot encoded features are unsupported."
                )
        return encoded
