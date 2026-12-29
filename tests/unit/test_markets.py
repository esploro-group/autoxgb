"""Market research template and leakage checks."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.templates import forward_returns, get_registry
from autoxgb.templates.markets import MARKET_TEMPLATE, market_metrics
from autoxgb.workspace import Workspace, WorkspaceError


def test_panel_horizon_uses_calendar_and_keeps_input_order():
    panel = pd.DataFrame(
        {"timestamp": [3, 1, 1, 2], "symbol": list("AABB"), "close": [12, 10, 5, 4]}
    )
    np.testing.assert_allclose(forward_returns(panel), [np.nan, np.nan, -0.2, np.nan])
    np.testing.assert_allclose(forward_returns(panel, 2), [np.nan, 0.2, np.nan, np.nan])
    with pytest.raises(ValueError, match="one row"):
        forward_returns(pd.concat([panel, panel]))
    with pytest.raises(ValueError, match="positive"):
        forward_returns(panel, 0)


def test_rank_ic_weights_periods_equally_and_omits_undefined():
    periods = np.array([1, 1, 1, 2, 2, 3])
    returns = np.array([-1, 1, 2, 1, 2, -1])
    scores = np.array([0.1, 0.6, 0.9, 0.8, 0.7, 0.3])
    metrics = market_metrics(periods, returns, scores, "classification")
    assert metrics == {"hit_rate": 1.0, "information_coefficient": 0.0}
    assert market_metrics(periods, returns, np.ones(6), "regression") == {"hit_rate": 4 / 6}


def test_reject_entity(tmp_path):
    with pytest.raises(WorkspaceError, match="entity_column.*recurring symbols"):
        Workspace(tmp_path).train(
            "unused.csv", "ret", template=MARKET_TEMPLATE, entity_column="symbol"
        )


@pytest.mark.parametrize("task,horizon", [("auto", 1), ("regression", 2)])
def test_random_walk_leakage_canary(tmp_path, task, horizon):
    assert MARKET_TEMPLATE in get_registry().list_templates()
    rng = np.random.default_rng(372)
    shape = (300, 40)
    steps = rng.normal(0, 0.01, shape)
    panel = pd.DataFrame(
        {
            "timestamp": np.repeat(np.arange(shape[0]), shape[1]),
            "symbol": np.tile(np.arange(shape[1]), shape[0]),
            "close": 100 * np.exp(steps.cumsum(axis=0)).ravel(),
            "last_move": steps.ravel(),
        }
    ).sample(frac=1, random_state=42)
    panel["ret"] = 100 * forward_returns(panel, horizon)
    csv = tmp_path / "panel.csv"
    panel.to_csv(csv, index=False)
    ws = Workspace(tmp_path / "ws")
    settings = {} if task == "auto" else {"label_horizon": horizon, "embargo": 3}
    meta = ws.train(
        csv,
        "ret",
        template=MARKET_TEMPLATE,
        task=task,
        n_trials=1,
        n_jobs=1,
        n_splits=3,
        **settings,
    )
    val = meta["validation"]
    assert val["strategy"] == "purged_kfold" and val["split_by"] == "period"
    assert val["label_horizon"] == horizon
    assert val["embargo"] == (1 if task == "auto" else 3)
    assert int(val["train_period"][1]) + horizon < int(val["holdout_period"][0])
    metrics = meta["template_metrics"]
    # About 2,400 holdout rows. Allow extra room for overlapping two-period labels.
    assert 0.45 <= metrics["hit_rate"] <= 0.55
    assert abs(metrics["information_coefficient"]) < 0.10
    assert ("roc_auc" if task == "auto" else "rmse") in metrics
    card = ws.model_card(meta["model_id"])["markdown"]
    assert "trading signal" in card
    assert f"label_horizon={horizon}, embargo={val['embargo']}" in card
    assert "ret" not in meta["input_columns"]
    for fold in val["folds"]:
        assert f"test from {fold['test_start']} to {fold['test_end']}" in card


@pytest.mark.parametrize("column", ["timestamp", "symbol"])
def test_required_keys(column):
    frame = pd.DataFrame({"timestamp": ["2026-01-01"], "symbol": ["A"], "close": [42]})
    with pytest.raises(ValueError, match="timestamp and symbol"):
        forward_returns(frame.drop(columns=column))


def test_rank_ic_uses_ties_and_order_within_period():
    periods = np.array([1, 2, 1, 2, 1])
    returns = np.array([-1, 2, 1, 3, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.8, 0.9])
    assert (
        market_metrics(periods, returns, scores, "classification")["information_coefficient"] == 1
    )
