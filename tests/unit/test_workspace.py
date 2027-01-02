"""Workspace predict and explain limit validation (#593)."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.workspace import Workspace, WorkspaceError


@pytest.mark.parametrize("max_rows", [0, -1, True, 1.5, "10"])
def test_predict_rejects_a_max_rows_that_is_not_a_positive_integer(tmp_path, max_rows):
    ws = Workspace(tmp_path / "ws")

    with pytest.raises(WorkspaceError, match="max_rows must be an integer >= 1"):
        ws.predict("any-model", records=[{"a": 1.0}], max_rows=max_rows)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "10"])
def test_explain_rejects_a_top_k_that_is_not_a_positive_integer(tmp_path, top_k):
    ws = Workspace(tmp_path / "ws")

    with pytest.raises(WorkspaceError, match="top_k must be an integer >= 1"):
        ws.explain("any-model", top_k=top_k)


@pytest.mark.parametrize("n_samples", [0, -1, True, 1.5, "10"])
def test_explain_rejects_an_n_samples_that_is_not_a_positive_integer(tmp_path, n_samples):
    ws = Workspace(tmp_path / "ws")

    with pytest.raises(WorkspaceError, match="n_samples must be an integer >= 1"):
        ws.explain("any-model", n_samples=n_samples)


def test_predict_with_max_rows_equal_to_the_row_count_returns_every_row(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=120), rng.normal(size=120)
    df = pd.DataFrame({"a": a, "b": b, "label": np.where(a + b > 0, "up", "down")})
    csv = tmp_path / "train.csv"
    df.to_csv(csv, index=False)

    ws = Workspace(tmp_path / "ws")
    model_id = ws.train(csv, "label", n_trials=1, n_jobs=1)["model_id"]

    result = ws.predict(model_id, data_path=csv, max_rows=len(df))

    assert result["n_rows"] == len(df)
    assert len(result["predictions"]) == len(df)
    assert result["truncated"] is False
