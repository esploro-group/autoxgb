"""Tests for SuggestionsEngine."""

import json

import numpy as np
import pandas as pd

from autoxgb.assistant.suggestions import Suggestion, SuggestionsEngine


def test_scaling_suggestion_serialises_integer_ranges():
    values = np.arange(100, dtype=np.int64)
    df = pd.DataFrame({"small": values, "large": values * 100_000})

    suggestions = SuggestionsEngine().analyze(df)
    json.dumps([s.to_dict() for s in suggestions])

    scaling = next(s for s in suggestions if s.id == "scaling")
    assert scaling.parameters == {"max_range": 9_900_000.0, "min_range": 99.0}
    assert all(type(value) is float for value in scaling.parameters.values())
    assert scaling.description == "Range ratio: 100000:1"


def test_analyze_skips_numeric_and_bool_columns_named_with_time_or_date():
    df = pd.DataFrame(
        {
            "lifetime_value": np.random.default_rng(0).random(50) * 1000,
            "runtime_minutes": range(50),
            "is_datetime": [True, False] * 25,
            "created_at_date": pd.date_range("2024-01-01", periods=50, freq="D"),
            "trade_date": [f"2024-01-{(i % 28) + 1:02d}" for i in range(50)],
        }
    )
    temporal_ids = {s.id for s in SuggestionsEngine().analyze(df) if s.id.startswith("temporal_")}
    assert temporal_ids == {"temporal_created_at_date", "temporal_trade_date"}


def test_analyze_handles_pandas_string_dtype():
    df = pd.DataFrame(
        {
            "city": pd.Series(["a", "b", "c"] * 10, dtype="string"),
            "amt": pd.Series(["1", "2", "3"] * 10, dtype="string"),
        }
    )
    string_ids = [s.id for s in SuggestionsEngine().analyze(df)]
    object_ids = [s.id for s in SuggestionsEngine().analyze(df.astype(object))]
    assert string_ids == ["dtype_amt", "encoding_city", "encoding_amt"]
    assert string_ids == object_ids


def test_analyze_handles_integer_column_names():
    df = pd.DataFrame(np.arange(30.0).reshape(10, 3))
    suggestions = SuggestionsEngine().analyze(df)

    assert isinstance(suggestions, list)
    assert all(isinstance(suggestion, Suggestion) for suggestion in suggestions)
    assert not any(suggestion.id.startswith("temporal_") for suggestion in suggestions)


def test_analyze_handles_other_non_string_column_names():
    df = pd.DataFrame(
        {
            (0, "a"): [1.0, 2.0, 3.0],
            1.5: [4.0, 5.0, 6.0],
            "value": [7.0, 8.0, 9.0],
        }
    )
    suggestions = SuggestionsEngine().analyze(df)

    assert isinstance(suggestions, list)
    assert not any(suggestion.id.startswith("temporal_") for suggestion in suggestions)


def test_analyze_still_detects_string_date_column():
    df = pd.DataFrame(
        {
            "trade_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    suggestions = SuggestionsEngine().analyze(df)

    assert any(suggestion.id == "temporal_trade_date" for suggestion in suggestions)
