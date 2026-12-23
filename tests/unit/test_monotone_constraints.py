"""Feature names must survive a different one-hot vocabulary in every training window."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from typer.testing import CliRunner
from xgboost import XGBRegressor

from autoxgb import AutoXGBTrainer
from autoxgb.cli.main import app
from autoxgb.training.calibration import fit_calibrator
from autoxgb.sklearn import AutoXGBRegressor


def data():
    rng = np.random.default_rng(52)
    x = pd.DataFrame(
        {
            "dti": rng.random(300),
            "region": ["east", "west"] * 60 + ["north", "east", "west"] * 60,
            "income": rng.random(300),
        }
    )
    # A local dip gives the unconstrained fit an incentive to reverse direction.
    y = x.dti - x.income + 0.4 * np.sin(12 * x.dti)
    return x, y


def test_constraints_follow_each_encoder_and_survive_reload(tmp_path, monkeypatch):
    x, y = data()
    # Scale the synthetic target so splits on both features clear the sampled gamma penalty.
    y = 100 * y
    x["day"] = pd.date_range("2020-01-01", periods=len(x))
    directions = {"income": -1, "dti": 1}
    fits = []
    fit = XGBRegressor.fit

    def record(model, frame, target, **kwargs):
        fits.append((list(frame), model.get_params()["monotone_constraints"], "eval_set" in kwargs))
        return fit(model, frame, target, **kwargs)

    monkeypatch.setattr(XGBRegressor, "fit", record)
    trainer = AutoXGBTrainer(
        task="regression",
        time_column="day",
        n_trials=1,
        n_splits=3,
        early_stopping_rounds=3,
        monotone_constraints=directions,
    ).fit(x, y)
    assert len({cols.index("dti") for cols, _, _ in fits}) > 1
    assert any(selector for _, _, selector in fits)
    assert all(params == directions for _, params, _ in fits)
    assert trainer.best_params["monotone_constraints"] == directions

    path = tmp_path / "model.pkl"
    trainer.monotone_constraints = {"dti": -1}  # Save the fitted directions, not later edits.
    trainer.save(path)
    restored = AutoXGBTrainer.load(path)
    assert restored.monotone_constraints == directions
    for name, sign in directions.items():
        grid = pd.DataFrame({"dti": [0.5] * 101, "region": "east", "income": 0.5})
        grid[name] = np.linspace(0, 1, len(grid))
        predictions = trainer.predict(grid)
        np.testing.assert_allclose(restored.predict(grid), predictions)
        changes = np.diff(predictions) * sign
        assert np.all(changes >= 0) and np.any(changes > 0)


@pytest.mark.parametrize(
    ("constraints", "error"),
    [
        ({"unknown": 1}, "unknown"),
        ({"region": 1}, "region"),
        ({"region_east": 1}, "region_east"),
        ({"dti": 2}, "dti"),
        ({"income": True}, "income"),
        ([1, -1], "feature name"),
    ],
)
def test_invalid_constraints_fail_before_tuning(constraints, error):
    x, y = data()
    with pytest.raises(ValueError, match=error):
        AutoXGBTrainer(n_trials=1, monotone_constraints=constraints).fit(x, y)


def test_column_detected_as_categorical_only_in_early_fold():
    x, y = data()
    x["day"] = pd.date_range("2020-01-01", periods=len(x))
    x.loc[:99, "dti"] = np.arange(100) % 2
    with pytest.raises(ValueError, match="dti"):
        AutoXGBTrainer(
            time_column="day", n_splits=3, n_trials=1, monotone_constraints={"dti": 1}
        ).fit(x, y)


def test_sklearn_clone_and_random_split():
    x, y = data()
    estimator = AutoXGBRegressor(n_trials=1, monotone_constraints={"income": -1})
    fitted = clone(estimator).fit(x, y)
    assert fitted.trainer_.model.get_params()["monotone_constraints"] == {"income": -1}


def test_cli_repeated_options_and_invalid_input(tmp_path):
    x, y = data()
    csv = tmp_path / "sample.csv"
    x.assign(target=y).to_csv(csv, index=False)
    args = ["train", str(csv), "target", "--n-trials", "1", "--output", str(tmp_path), "--json"]
    runner = CliRunner()
    for invalid in (["--monotone", "dti:2"], ["--monotone", "dti:+1", "--monotone", "dti:-1"]):
        result = runner.invoke(app, args + invalid)
        assert result.exit_code != 0
        assert "dti" in json.loads(result.stdout)["error"]["message"]
    result = runner.invoke(app, args + ["--monotone", "dti:+1", "--monotone", "income:-1"])
    assert result.exit_code == 0, result.output
    assert AutoXGBTrainer.load(tmp_path / "model.pkl").monotone_constraints == {
        "dti": 1,
        "income": -1,
    }


def test_binary_constraints_apply_to_positive_class():
    x, y = data()
    trainer = AutoXGBTrainer(
        task="classification", n_trials=1, monotone_constraints={"dti": 1}
    ).fit(x, (y > 0).astype(int))
    grid = pd.DataFrame({"dti": np.linspace(0, 1, 101), "region": "east", "income": 0.5})
    changes = np.diff(trainer.predict_proba(grid)[:, 1])
    assert np.all(changes >= 0) and np.any(changes > 0)


def test_calibration_cannot_reverse_a_constrained_score():
    folds = [(np.array([0.1, 0.2, 0.8, 0.9]), np.array([1, 1, 0, 0]))]
    with pytest.raises(ValueError, match="reverse"):
        fit_calibrator("sigmoid", folds, require_monotone=True)


def test_ambiguous_one_hot_name_and_unsupported_tasks():
    x, y = data()
    trainer = AutoXGBTrainer(task="classification", n_trials=1, monotone_constraints={"dti": 1})
    with pytest.raises(ValueError, match="binary"):
        trainer.fit(x, np.arange(len(x)) % 3)
    with pytest.raises(ValueError, match="fit_temporal"):
        trainer.fit_temporal(x, "day", "target")
    x["region_east"] = x.dti
    with pytest.raises(ValueError, match="region_east"):
        AutoXGBTrainer(n_trials=1, monotone_constraints={"region_east": 1}).fit(x, y)
