"""Data-only inference state for AutoEncoder, in encoded column order."""

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from autoxgb.preprocessing.encoder import AutoEncoder, _SCALERS

_Category = str | int | float | bool


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Categorical(_Record):
    name: str
    fill: _Category | None
    object_input: bool


class _Vocabulary(_Categorical):
    kind: Literal["onehot", "label"]
    values: list[_Category] = Field(min_length=1)
    dtype: Literal[
        "object",
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool",
    ]


class _Target(_Categorical):
    kind: Literal["target"]
    values: list[_Category] = Field(min_length=1)
    means: list[float]
    global_mean: float


class _Numeric(_Record):
    name: str
    fill: float | None
    offset: float
    scale: float = Field(gt=0)
    dtype: Literal["float16", "float32", "float64"]


class _Spec(_Record):
    categorical_strategy: str
    numerical_strategy: str
    max_categories: int
    handle_missing: bool
    categorical: list[_Vocabulary | _Target]
    numerical: list[_Numeric]


def _scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def to_spec(encoder: AutoEncoder) -> dict[str, Any]:
    """Store only fitted values, never class names or Python objects."""
    if type(encoder) is not AutoEncoder or not (encoder.encoders_ or encoder.scalers_):
        raise ValueError("Native export requires a fitted AutoEncoder")

    def fill(col: str) -> Any:
        return _scalar(encoder.imputers_[col].statistics_[0]) if encoder.handle_missing else None

    categorical = []
    for col in encoder.categorical_cols_:
        info = encoder.encoders_[col]
        entry = dict(
            name=col,
            kind=info["type"],
            fill=fill(col),
            object_input=encoder.handle_missing
            and encoder.imputers_[col].statistics_.dtype.kind == "O",
        )
        if info["type"] == "target":
            target = encoder.target_encoding_map_[col]
            # JSON object keys would turn numerical categories into strings.
            entry.update(
                values=[_scalar(k) for k in target["mapping"]],
                means=list(target["mapping"].values()),
                global_mean=target["global_mean"],
            )
        elif info["type"] in ("onehot", "label"):
            fitted = info["encoder"]
            values = fitted.categories_[0] if info["type"] == "onehot" else fitted.classes_
            entry.update(values=values.tolist(), dtype=str(values.dtype))
        else:
            raise ValueError("Unsupported categorical encoding")
        categorical.append(entry)

    numerical = []
    for col in encoder.numerical_cols_:
        scaler = encoder.scalers_[col]
        if type(scaler) is not _SCALERS[encoder.numerical_strategy]:
            raise ValueError("Unexpected fitted scaler")
        if encoder.numerical_strategy == "standard":
            offset = scaler.mean_
        elif encoder.numerical_strategy == "minmax":
            offset = scaler.min_
        else:
            offset = scaler.center_
        numerical.append(
            dict(
                name=col,
                fill=fill(col),
                offset=offset[0],
                scale=scaler.scale_[0],
                dtype=str(scaler.scale_.dtype),
            )
        )
    return _Spec.model_validate(
        dict(**encoder.get_params(), categorical=categorical, numerical=numerical)
    ).model_dump(mode="json")


def from_spec(spec: dict[str, Any]) -> AutoEncoder:
    """Rebuild transformers from their finite statistics and fixed vocabularies."""
    state = _Spec.model_validate(spec)
    encoder = AutoEncoder(
        state.categorical_strategy,
        state.numerical_strategy,
        state.handle_missing,
        state.max_categories,
    )
    columns = [*state.categorical, *state.numerical]
    if not columns or len({c.name for c in columns}) != len(columns):
        raise ValueError("Missing or duplicate preprocessing columns")
    if any((c.fill is not None) != state.handle_missing for c in columns):
        raise ValueError("Inconsistent imputation settings")

    for cat in state.categorical:
        col = cat.name
        encoder.categorical_cols_.append(col)
        if state.handle_missing:
            # A single known fill value recovers the fitted mode, including
            # sklearn's missing-value handling, without serialising private fields.
            sample = pd.DataFrame({col: [cat.fill]}, dtype=object if cat.object_input else None)
            encoder.imputers_[col] = SimpleImputer(
                strategy="most_frequent", missing_values=pd.NA, keep_empty_features=True
            ).fit(sample)
        if len(set(cat.values)) != len(cat.values):
            raise ValueError("Duplicate categories")
        info: dict[str, Any] = {"type": cat.kind}
        if isinstance(cat, _Target):
            encoder.target_encoding_map_[col] = {
                "mapping": dict(zip(cat.values, cat.means, strict=True)),
                "global_mean": cat.global_mean,
            }
        elif cat.kind == "onehot":
            try:
                frame = pd.DataFrame({col: cat.values}, dtype=cat.dtype)
                hot = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(frame)
            except (TypeError, OverflowError) as exc:
                raise ValueError("Invalid one-hot vocabulary") from exc
            if hot.categories_[0].tolist() != cat.values:
                raise ValueError("Inconsistent one-hot vocabulary")
            info["encoder"] = hot
        else:
            if not all(isinstance(v, str) for v in cat.values):
                raise ValueError("Label categories must be strings")
            info["encoder"] = LabelEncoder().fit(np.array(cat.values, dtype=object))
            if info["encoder"].classes_.tolist() != cat.values:
                raise ValueError("Inconsistent label vocabulary")
        encoder.encoders_[col] = info
        if cat.kind == "onehot":
            encoder.feature_names_.extend(info["encoder"].get_feature_names_out([col]).tolist())
        else:
            encoder.feature_names_.append(col)

    for num in state.numerical:
        col = num.name
        encoder.numerical_cols_.append(col)
        encoder.feature_names_.append(col)
        if state.handle_missing:
            encoder.imputers_[col] = SimpleImputer(strategy="mean").fit(
                pd.DataFrame({col: [num.fill]})
            )
        scaler = _SCALERS[state.numerical_strategy]()
        scaler.n_features_in_ = 1
        scaler.feature_names_in_ = np.array([col], dtype=object)
        scaler.scale_ = np.array([num.scale], dtype=num.dtype)
        if state.numerical_strategy == "standard":
            scaler.mean_ = np.array([num.offset])
        elif state.numerical_strategy == "minmax":
            scaler.min_ = np.array([num.offset], dtype=num.dtype)
        else:
            scaler.center_ = np.array([num.offset])
        encoder.scalers_[col] = scaler
    return encoder
