"""Time-aware validation in AutoXGBTrainer (walk-forward + out-of-time holdout)."""

import numpy as np
import optuna
import pandas as pd
import pytest
from typer.testing import CliRunner

from autoxgb import AutoXGBTrainer
from autoxgb.cli.main import app
from autoxgb.reporting.model_card import ModelCardGenerator


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    n = 400
    dates = pd.date_range("2015-01-01", periods=n, freq="W")
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    signal = 0.8 * x1 - 0.5 * x2 + rng.normal(scale=0.7, size=n)
    df = pd.DataFrame(
        {
            "date": dates,
            "x1": x1,
            "x2": x2,
            "sector": rng.choice(["fin", "tech", "energy"], size=n),
            "sign": np.where(signal > 0, 1, -1),  # labels that are not 0..k-1
        }
    )
    # shuffle so the trainer has to restore time order itself
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)


def test_missing_time_column_rejects_random_holdout(panel):
    X = panel[["x1", "x2"]]
    trainer = AutoXGBTrainer(time_column="date", n_trials=1)
    with pytest.raises(ValueError, match="time_column 'date' not found.*x1.*x2"):
        trainer.fit(X, panel["sign"])
    assert trainer.label_encoder is None
    assert trainer.preprocessor is None


def test_explicit_validation_data_does_not_require_time_column(panel):
    X, y = panel[["x1", "x2"]], panel["sign"]
    trainer = AutoXGBTrainer(time_column="date", n_trials=1)
    trainer.fit(X.iloc[:300], y.iloc[:300], validation_data=(X.iloc[300:], y.iloc[300:]))
    assert trainer.validation_summary()["strategy"] == "user_validation_set"


@pytest.mark.parametrize("time_column", ["nosuch", "sign"])
def test_cli_missing_time_column_lists_only_features(panel, tmp_path, time_column):
    data = tmp_path / "sample.csv"
    panel[["x1", "x2", "sign"]].to_csv(data, index=False)
    output = tmp_path / "output"
    result = CliRunner().invoke(
        app,
        [
            "train",
            str(data),
            "sign",
            "--time-column",
            time_column,
            "--n-trials",
            "1",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 1
    assert f"Time column '{time_column}' not found" in result.output
    assert "Available columns: x1, x2" in result.output.splitlines()
    assert not (output / "model.pkl").exists()


def test_walk_forward_classification(panel):
    X, y = panel.drop(columns=["sign"]), panel["sign"]
    trainer = AutoXGBTrainer(
        task="classification", n_trials=3, time_column="date", n_splits=4, gap=2, metric="roc_auc"
    )
    seen = []
    trainer.fit(X, y, test_size=0.2, progress_callback=seen.append)

    info = trainer.validation_summary()
    assert info["strategy"] == "walk_forward"
    assert info["n_splits"] == 4
    # holdout is strictly after the training window
    assert pd.Timestamp(info["holdout_period"][0]) > pd.Timestamp(info["train_period"][1])
    for fold in info["folds"]:
        assert pd.Timestamp(fold["test_start"]) > pd.Timestamp(fold["train_end"])

    wf = trainer.walk_forward_results
    assert wf["n_splits"] == 4 and "roc_auc" in wf["mean"]
    assert "date" not in trainer.feature_names
    assert [p["trial"] for p in seen] == [1, 2, 3]

    rows = info["trial_scores"]
    assert [row["trial_id"] for row in rows] == [0, 1, 2]
    assert all(row["state"] == "complete" and len(row["scores"]) == 4 for row in rows)
    assert max(np.mean(row["scores"]) for row in rows) == pytest.approx(wf["mean"]["roc_auc"])

    # original labels round-trip
    assert set(trainer.predict(X)) <= {-1, 1}
    assert list(trainer.classes_) == [-1, 1]
    assert trainer.predict_proba(X).shape == (len(X), 2)


def test_save_load_keeps_validation(panel, tmp_path):
    X, y = panel.drop(columns=["sign"]), panel["sign"]
    trainer = AutoXGBTrainer(task="classification", n_trials=2, time_column="date", n_splits=3)
    trainer.fit(X, y)
    trainer.save(tmp_path / "m.pkl")
    loaded = AutoXGBTrainer.load(tmp_path / "m.pkl")
    assert loaded.walk_forward_results == trainer.walk_forward_results
    np.testing.assert_array_equal(loaded.predict(X), trainer.predict(X))


def test_multiclass_string_labels():
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    y = pd.Series(np.select([x < -0.5, x > 0.5], ["down", "up"], default="flat"))
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=n)})
    trainer = AutoXGBTrainer(task="auto", n_trials=2)
    trainer.fit(X, y)
    assert trainer.task == "classification"
    assert trainer.validation_summary()["strategy"] == "random_holdout"
    assert "trial_scores" not in trainer.validation_summary()
    assert set(trainer.predict(X)) <= {"down", "flat", "up"}
    assert trainer.predict_proba(X).shape[1] == 3


def test_regression_walk_forward():
    rng = np.random.default_rng(2)
    n = 250
    X = pd.DataFrame({"t": np.arange(n), "a": rng.normal(size=n)})
    y = 2 * X["a"] + rng.normal(scale=0.1, size=n)
    trainer = AutoXGBTrainer(
        task="regression", n_trials=2, time_column="t", n_splits=3, metric="mae"
    )
    trainer.fit(X, y)
    assert trainer.optimisation_metric == "mae"
    assert set(trainer.walk_forward_results["mean"]) >= {"rmse", "mae"}
    info = trainer.validation_summary()
    assert info["tuning_metric"] == "mae"
    assert info["tuning_mean"] == pytest.approx(trainer.walk_forward_results["mean"]["mae"])
    assert max(np.mean(row["scores"]) for row in info["trial_scores"]) == pytest.approx(
        -info["tuning_mean"]
    )


def test_random_holdout_is_not_used_for_tuning(monkeypatch):
    """Optuna must select on an inner split of the training rows; the reported
    holdout is evaluated once, by the final model."""
    rng = np.random.default_rng(5)
    n = 500
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int))

    eval_sizes = []
    original = AutoXGBTrainer._evaluate

    def spy(self, task, model, X_eval, y_eval):
        eval_sizes.append(len(y_eval))
        return original(self, task, model, X_eval, y_eval)

    monkeypatch.setattr(AutoXGBTrainer, "_evaluate", spy)
    trainer = AutoXGBTrainer(task="classification", n_trials=3, metric="roc_auc")
    trainer.fit(X, y, test_size=0.2)

    holdout, inner = 100, 80  # 20% of 500; 20% of the 400 training rows
    assert eval_sizes[:-1] == [inner] * 3  # one per Optuna trial
    assert eval_sizes[-1] == holdout  # final model on the untouched holdout
    assert trainer.validation_info["tuning"] == "inner_split"
    assert "inner 20% split" in trainer.validation_info["description"]


def test_tiny_data_falls_back_and_says_so():
    X = pd.DataFrame({"a": np.arange(15.0)})
    y = pd.Series([0, 1] * 7 + [0])
    trainer = AutoXGBTrainer(task="classification", n_trials=1)
    trainer.fit(X, y, test_size=0.2)
    assert trainer.validation_info["tuning"] == "holdout"
    assert "optimistic" in trainer.validation_info["description"]


@pytest.mark.parametrize("uneven", [False, True])
def test_walk_forward_by_period(uneven, tmp_path):
    dates = pd.bdate_range("2026-01-05", periods=31)
    counts = [10] * 31 if not uneven else [2] * 25 + [12] * 6
    frame = pd.DataFrame({"date": dates.repeat(counts)})
    frame["row"] = np.arange(len(frame))
    frame = frame.sample(frac=1, random_state=31).reset_index(drop=True)
    trainer = AutoXGBTrainer(
        time_column="date", split_by="period", task="classification", gap=2, n_splits=3, n_trials=1
    )
    trainer.fit(frame, frame["row"] % 2, test_size=0.2)
    info = trainer.validation_summary()
    assert info["split_by"] == "period"
    assert info["n_periods"] == 31
    assert "split by period: 31 dates" in info["description"]
    assert len(info["folds"]) == 3
    for fold in info["folds"]:
        end = dates.get_loc(pd.Timestamp(fold["train_end"]))
        start = dates.get_loc(pd.Timestamp(fold["test_start"]))
        assert end + 2 < start
        assert fold["train_rows"] == sum(counts[: end + 1])
        assert fold["test_rows"] == sum(counts[start : start + 4])
    assert pd.Timestamp(info["train_period"][1]) == dates[-9]
    assert pd.Timestamp(info["holdout_period"][0]) == dates[-6]
    expected = frame[frame.date >= dates[-6]].sort_values("date", kind="stable")
    np.testing.assert_array_equal(trainer.holdout_features_["row"], expected["row"])
    if uneven:
        assert len(expected) == 72 != round(0.2 * len(frame))
    trainer.save(tmp_path / "period.pkl")
    restored = AutoXGBTrainer.load(tmp_path / "period.pkl")
    assert restored.split_by == "period"
    assert restored.validation_summary() == info


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"split_by": "week"}, "split_by"),
        ({"split_by": "period"}, "time_column"),
        ({"split_by": "period", "time_column": "date", "gap": -1}, "gap"),
        ({"split_by": "period", "time_column": "date", "gap": 12}, "Not enough"),
    ],
)
def test_bad_period_configuration_cannot_fall_back_to_random_holdout(kwargs, message):
    X = pd.DataFrame({"date": np.repeat(np.arange(10), 10), "x": np.arange(100)})
    with pytest.raises(ValueError, match=message):
        AutoXGBTrainer(n_trials=1, **kwargs).fit(X, X["x"] % 2)


def test_default_row_boundaries():
    # 100 rows, 20 held out and two embargoed leave 78 for tuning.
    # Each test window gets (78 - 3 * 2) // 4 = 18 rows.
    X = pd.DataFrame({"t": np.arange(100), "feature": np.arange(100)})
    trainer = AutoXGBTrainer(time_column="t", gap=2, n_splits=3, n_trials=1)
    trainer.fit(X, X["feature"] % 2, test_size=0.2)
    info = trainer.validation_summary()
    assert info["train_period"] == [0, 77]
    assert info["holdout_period"] == [80, 99]
    assert [(f["train_end"], f["test_start"], f["test_end"]) for f in info["folds"]] == [
        (21, 24, 41),
        (39, 42, 59),
        (57, 60, 77),
    ]


def test_cli_saves_period_split(tmp_path):
    data = tmp_path / "panel.csv"
    frame = pd.DataFrame({"day": np.repeat(np.arange(30), 4), "x": np.arange(120)})
    frame["label"] = frame.x % 2
    frame.to_csv(data, index=False)
    output = tmp_path / "out"
    args = [
        "train",
        str(data),
        "label",
        "--split-by",
        "period",
        "--gap",
        "2",
        "--n-splits",
        "3",
        "--n-trials",
        "1",
        "--output",
        str(output),
    ]
    missing = CliRunner().invoke(app, args)
    assert missing.exit_code != 0
    assert not (output / "model.pkl").exists()
    result = CliRunner().invoke(app, [*args, "--time-column", "day"])
    assert result.exit_code == 0, result.output
    info = AutoXGBTrainer.load(output / "model.pkl").validation_summary()
    assert info["split_by"] == "period"
    assert info["train_period"] == [0, 21]
    assert info["holdout_period"] == [24, 29]


@pytest.mark.parametrize(("mode", "gap"), [("row", 4), ("period", 1)])
def test_entity_exclusion_preserves_windows(mode, gap, monkeypatch, tmp_path):
    from autoxgb.preprocessing.encoder import AutoEncoder

    # Each day has a returning account, two new ones and a rotating account.
    frame = pd.DataFrame(
        {
            "day": np.repeat(np.arange(25), 4),
            "account": [f"new{i}" for i in range(100)],
            "x": np.arange(100),
        }
    )
    frame.loc[::4, "account"] = "repeat"
    frame.loc[1::4, "account"] = [f"group{i % 7}" for i in range(25)]
    frame = frame.sample(frac=1, random_state=63)
    ordered = frame.sort_values("day", kind="stable").reset_index(drop=True)
    seen = []
    fit = AutoEncoder.fit

    def record(self, X, y=None):
        assert list(X.columns) == ["x"]
        assert X.x.tolist() == y.tolist()
        seen.append(X.x.tolist())
        return fit(self, X, y)

    monkeypatch.setattr(AutoEncoder, "fit", record)
    trainer = AutoXGBTrainer(
        time_column="day",
        entity_column="account",
        split_by=mode,
        gap=gap,
        n_splits=3,
        task="regression",
        n_trials=1,
    ).fit(frame, frame.x)
    info = trainer.validation_summary()
    assert info["entity_column"] == "account"
    assert trainer.preprocessor.feature_names_ == ["x"]
    assert len(seen) == 4
    # 76 pre-holdout rows, then a four-row gap. Each tuning test spans 16 rows.
    for idx, (start, end) in enumerate([(80, 100), (28, 44), (44, 60), (60, 76)]):
        train, test = ordered.iloc[: start - 4], ordered.iloc[start:end]
        dropped = train.account.isin(test.account)
        assert seen[idx] == train.loc[~dropped, "x"].tolist()
        assert train.day.max() < test.day.min()
        if idx:
            window = info["folds"][idx - 1]
            assert window["test_rows"] == len(test)
            assert window["train_rows"] == len(seen[idx])
            assert [window["test_start"], window["test_end"]] == [test.day.min(), test.day.max()]
        else:
            window = info["holdout_exclusions"]
            assert trainer.holdout_features_.x.tolist() == test.x.tolist()
        assert window["excluded_rows"] == dropped.sum()
        assert window["excluded_entities"] == train.loc[dropped, "account"].nunique()

    trainer.save(tmp_path / "model.pkl")
    restored = AutoXGBTrainer.load(tmp_path / "model.pkl")
    assert restored.entity_column == "account"
    assert restored.validation_summary() == info
    np.testing.assert_array_equal(restored.predict(frame[["x"]]), trainer.predict(frame))


def test_entity_exclusion_rejects_invalid_inputs_and_empty_windows():
    frame = pd.DataFrame({"day": np.arange(100), "account": "a", "x": np.arange(100)})
    with pytest.raises(ValueError, match="time_column"):
        AutoXGBTrainer(entity_column="account", n_trials=1).fit(frame, frame.x)
    for name in ("day", "missing"):
        with pytest.raises(ValueError, match="entity_column"):
            AutoXGBTrainer(time_column="day", entity_column=name, n_trials=1).fit(frame, frame.x)
    trainer = AutoXGBTrainer(time_column="day", entity_column="account", n_splits=3, n_trials=1)
    with pytest.raises(ValueError, match="validation_data"):
        trainer.fit(frame, frame.x, validation_data=(frame, frame.x))
    with pytest.raises(ValueError, match="missing"):
        trainer.fit(frame.assign(account=None), frame.x)
    with pytest.raises(ValueError, match="fold 0"):
        trainer.fit(frame, frame.x)
    frame["account"] = frame.day // 5
    frame.loc[80:, "account"] = np.arange(20)
    with pytest.raises(ValueError, match="holdout"):
        trainer.fit(frame, frame.x)


def test_cli_entity_column(tmp_path):
    path = tmp_path / "accounts.csv"
    x = np.arange(100)
    pd.DataFrame({"day": x, "id": np.where(x % 4, x, -1), "x": x, "label": x % 2}).to_csv(
        path, index=False
    )
    result = CliRunner().invoke(
        app,
        [
            "train",
            str(path),
            "label",
            "--time-column",
            "day",
            "--entity-column",
            "id",
            "--n-trials",
            "1",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    trainer = AutoXGBTrainer.load(tmp_path / "out" / "model.pkl")
    assert trainer.feature_names == ["x"]
    assert trainer.validation_info["holdout_exclusions"] == {
        "excluded_rows": 20,
        "excluded_entities": 1,
    }


@pytest.mark.parametrize("mode", ["row", "period"])
def test_duration_holdout_over_weekend(mode, tmp_path):
    dates = pd.bdate_range(end="2026-01-16", periods=25)
    X = pd.DataFrame({"date": dates.astype(str), "x": np.arange(25)}).sample(frac=1, random_state=0)
    trainer = AutoXGBTrainer(time_column="date", split_by=mode, gap="1D", n_trials=1, n_splits=3)
    trainer.fit(X, X.x % 2, test_size=0.2)
    trainer.save(tmp_path / "model.pkl")
    restored = AutoXGBTrainer.load(tmp_path / "model.pkl")
    info = restored.validation_summary()
    assert restored.gap == info["gap"] == "1D"
    assert info["holdout_period"][0].startswith("2026-01-12")
    assert info["train_period"][1].startswith("2026-01-09")
    for fold in info["folds"]:
        assert pd.Timestamp(fold["train_end"]) + pd.Timedelta("1D") < pd.Timestamp(
            fold["test_start"]
        )


@pytest.mark.parametrize(
    "gap,message",
    [
        ("1D", "time_column"),
        ("0D", "gap"),
        ("-1D", "gap"),
        ("bad", "gap"),
        ("NaT", "gap"),
        ("100D", "holdout"),
        ("10D", "fold 0"),
    ],
)
def test_duration_errors(gap, message):
    X = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=30), "x": np.arange(30)})
    trainer = AutoXGBTrainer(
        time_column=None if gap == "1D" else "date", gap=gap, n_splits=3, n_trials=1
    )
    with pytest.raises(ValueError, match=message):
        trainer.fit(X, X.x % 2, test_size=0.2)


def test_purged_fit_uses_only_eligible_rows_and_scores_holdout_once(monkeypatch):
    from autoxgb.preprocessing.encoder import AutoEncoder

    frame = pd.DataFrame({"time": np.arange(28), "x": np.arange(28)}).sample(frac=1, random_state=7)
    fitted, scored = [], []
    fit, evaluate = AutoEncoder.fit, AutoXGBTrainer._evaluate

    def record_fit(self, X, y=None):
        fitted.append(X.x.tolist())
        assert X.x.tolist() == y.tolist()
        return fit(self, X, y)

    def record_score(self, task, model, X_enc, y_enc):
        scored.append(y_enc.tolist())
        return evaluate(self, task, model, X_enc, y_enc)

    monkeypatch.setattr(AutoEncoder, "fit", record_fit)
    monkeypatch.setattr(AutoXGBTrainer, "_evaluate", record_score)
    trainer = AutoXGBTrainer(
        time_column="time",
        cv="purged_kfold",
        n_splits=4,
        label_horizon=2,
        embargo=1,
        task="regression",
        n_trials=1,
    )
    trainer.fit(frame, frame.x, test_size=6 / 28)
    info = trainer.validation_summary()
    assert info["strategy"] == "purged_kfold"
    assert "trial_scores" not in info
    # The final two pre-holdout labels reach into the holdout. The remaining 20 rows
    # form four test blocks. For rows 5..9, purge 3,4,10,11 and embargo 12.
    assert fitted[0] == list(range(20))
    assert fitted[2] == [0, 1, 2, *range(13, 20)]
    assert all(max(rows) < 20 for rows in fitted)
    assert scored[-1] == list(range(22, 28))
    assert all(max(rows) < 20 for rows in scored[:-1])
    assert len(trainer.walk_forward_results["folds"]) == 4
    assert [(f["purged_rows"], f["embargoed_rows"]) for f in info["folds"]] == [
        (2, 1),
        (4, 1),
        (4, 1),
        (2, 0),
    ]


def test_purged_period_card_counts_rows_before_entity_exclusion(tmp_path):
    from autoxgb.workspace import Workspace

    day = np.repeat(np.arange(28), 2 + np.arange(28) % 2)
    x = np.arange(len(day))
    data = tmp_path / "panel.csv"
    pd.DataFrame(
        {"day": day, "account": np.where(pd.Series(day).duplicated(), x, -1), "x": x, "y": x % 2}
    ).to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    result = ws.train(
        data,
        "y",
        time_column="day",
        entity_column="account",
        split_by="period",
        cv="purged_kfold",
        label_horizon=2,
        embargo=1,
        n_splits=4,
        n_trials=1,
        test_size=6 / 28,
    )
    info = result["validation"]
    assert info["holdout_period"] == [22, 27]
    assert info["train_period"] == [0, 19]
    second = info["folds"][1]
    assert (second["test_start"], second["test_end"]) == (5, 9)
    assert second["purged_rows"] == 10
    assert second["embargoed_rows"] == 2
    assert second["excluded_rows"] == 10
    card = ws.model_card(result["model_id"])["markdown"]
    assert "purged k-fold" in card.lower() and "after the test window" in card
    assert "label_horizon=2" in card and "embargo=1" in card
    assert "10 purged" in card and "2 embargoed" in card
    assert "train through" not in card


def test_purged_cli_and_saved_parameters(tmp_path):
    data = tmp_path / "panel.csv"
    x = np.arange(60)
    pd.DataFrame({"day": x, "x": x, "label": x % 2}).to_csv(data, index=False)
    output = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [
            "train",
            str(data),
            "label",
            "--time-column",
            "day",
            "--cv",
            "purged_kfold",
            "--label-horizon",
            "2",
            "--embargo",
            "1",
            "--n-trials",
            "1",
            "--output",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Purged k-fold" in result.output
    saved = AutoXGBTrainer.load(output / "model.pkl")
    assert (saved.cv, saved.label_horizon, saved.embargo) == ("purged_kfold", 2, 1)
    assert saved.validation_summary()["label_horizon"] == 2


@pytest.mark.parametrize(
    "params",
    [
        {"cv": "unknown"},
        {"cv": "purged_kfold"},
        {"cv": "purged_kfold", "time_column": "t", "n_splits": 1},
        {"cv": "purged_kfold", "time_column": "t", "label_horizon": -1},
        {"cv": "purged_kfold", "time_column": "t", "embargo": -1},
        {"time_column": "t", "embargo": 1},
    ],
)
def test_purged_invalid_configuration(params):
    x = np.arange(40)
    with pytest.raises(ValueError, match="cv|time_column|n_splits|label_horizon|embargo"):
        AutoXGBTrainer(n_trials=1, **params).fit(pd.DataFrame({"t": x, "x": x}), x % 2)


def test_pruning_records_fold_means_and_excludes_pruned_trial(panel, monkeypatch, tmp_path):
    # The pruned trial has a better partial score. Only the completed one can win.
    studies = []
    decisions = []

    def prune_second(pruner, study, trial):
        decisions.append((trial.number, trial.last_step))
        return trial.number == 1

    create = optuna.create_study

    def capture_study(**kwargs):
        studies.append(create(**kwargs))
        return studies[-1]

    monkeypatch.setattr(optuna, "create_study", capture_study)
    monkeypatch.setattr(optuna.pruners.MedianPruner, "prune", prune_second)
    trainer = AutoXGBTrainer(n_trials=2, n_splits=5, time_column="date", pruning=True)
    scores = iter([0.1] * 5 + [0.7, 0.8, 0.9, 1.0, 1.0])
    monkeypatch.setattr(trainer, "_score", lambda *args: next(scores))
    progress = []
    trainer.fit(panel.drop(columns="sign"), panel.sign, progress_callback=progress.append)

    first, second = studies[0].trials
    assert first.state == optuna.trial.TrialState.COMPLETE
    assert second.state == optuna.trial.TrialState.PRUNED
    assert decisions == [(0, 3), (0, 4), (1, 3)]
    assert second.intermediate_values == pytest.approx({1: 0.7, 2: 0.75, 3: 0.8})
    assert first.intermediate_values == pytest.approx(dict.fromkeys(range(1, 6), 0.1))
    assert studies[0].best_trial.number == first.number
    assert all(trainer.best_params[k] == v for k, v in first.params.items())
    assert [event["best_value"] for event in progress] == pytest.approx([0.1, 0.1])
    assert trainer.walk_forward_results["n_splits"] == 5

    path = tmp_path / "pruned.pkl"
    trainer.save(path)
    loaded = AutoXGBTrainer.load(path)
    assert loaded.pruning
    info = loaded.validation_summary()
    assert info["pruned_trials"] == 1
    assert info["trial_scores"] == [
        {"trial_id": 0, "state": "complete", "scores": [0.1] * 5},
        {"trial_id": 1, "state": "pruned", "scores": [0.7, 0.8, 0.9, None, None]},
    ]
    assert info["pbo"]["excluded_trials"] == 1
    assert info["trial_scores"] == trainer.validation_summary()["trial_scores"]
    card = ModelCardGenerator(model_name="test")
    card.add_training_details(n_samples=len(panel), validation_info=info)
    assert "**Pruned trials:** 1" in card.generate()
    assert "Probability of backtest overfitting" not in card.generate()


def test_pruning_is_opt_in(panel, monkeypatch):
    study = optuna.create_study(direction="maximize")
    monkeypatch.setattr(optuna, "create_study", lambda **kwargs: study)
    trainer = AutoXGBTrainer(n_trials=1, n_splits=3, time_column="date")
    trainer.fit(panel.drop(columns="sign"), panel.sign)
    assert not study.trials[0].intermediate_values
    assert "pruned_trials" not in trainer.validation_summary()


def test_pruning_requires_folds(panel):
    trainer = AutoXGBTrainer(n_trials=1, pruning=True)
    with pytest.raises(ValueError, match="pruning requires"):
        trainer.fit(panel[["x1", "x2"]], panel.sign)


def test_training_resources_reach_every_fit(panel, monkeypatch, tmp_path):
    from xgboost import XGBClassifier

    calls = []
    fit = XGBClassifier.fit

    def record(model, *args, **kwargs):
        calls.append((model.n_jobs, model.device))
        return fit(model, *args, **kwargs)

    monkeypatch.setattr(XGBClassifier, "fit", record)
    trainer = AutoXGBTrainer(n_trials=1, time_column="date", n_splits=3, n_jobs=2, device="cpu")
    trainer.fit(panel.drop(columns="sign"), panel.sign)
    assert calls == [(2, "cpu")] * 7  # tuning, reporting and final fit
    path = tmp_path / "resources.pkl"
    trainer.save(path)
    loaded = AutoXGBTrainer.load(path)
    assert (loaded.n_jobs, loaded.device, loaded.optuna_jobs) == (2, "cpu", 1)
    assert loaded.best_params["n_jobs"] == 2
    assert loaded.best_params["device"] == "cpu"


def test_optuna_parallelism_is_separate(panel, monkeypatch):
    jobs = []
    optimise = optuna.Study.optimize

    def record(study, *args, **kwargs):
        jobs.append(kwargs["n_jobs"])
        return optimise(study, *args, **kwargs)

    monkeypatch.setattr(optuna.Study, "optimize", record)
    trainer = AutoXGBTrainer(n_trials=1, n_jobs=2, optuna_jobs=3)
    with pytest.warns(UserWarning, match="oversubscribe"):
        trainer.fit(panel[["x1", "x2"]], panel.sign)
    assert jobs == [3]
    assert trainer.model.n_jobs == 2


def test_cuda_fallback_fails_before_tuning(panel, monkeypatch):
    import xgboost

    monkeypatch.setattr(
        xgboost.Booster,
        "save_config",
        lambda self: '{"learner":{"generic_param":{"device":"cpu"}}}',
    )
    trainer = AutoXGBTrainer(n_trials=1, device="cuda")
    with pytest.raises(ValueError, match="CUDA"):
        trainer.fit(panel[["x1", "x2"]], panel.sign)
    assert trainer.model is None


def test_cli_training_controls(panel, tmp_path):
    data = tmp_path / "panel.csv"
    panel.to_csv(data, index=False)
    result = CliRunner().invoke(
        app,
        [
            "train",
            str(data),
            "sign",
            "--time-column",
            "date",
            "--n-splits",
            "3",
            "--n-trials",
            "1",
            "--pruning",
            "--early-stopping-rounds",
            "4",
            "--n-jobs",
            "1",
            "--device",
            "cpu",
            "--optuna-jobs",
            "2",
            "--output",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Pruned trials: 0" in result.output
    loaded = AutoXGBTrainer.load(tmp_path / "model.pkl")
    assert (loaded.pruning, loaded.n_jobs, loaded.device, loaded.optuna_jobs) == (True, 1, "cpu", 2)
    assert loaded.early_stopping_rounds == 4


@pytest.mark.parametrize("options", [{"n_jobs": 0}, {"optuna_jobs": -2}, {"device": "tpu"}])
def test_invalid_training_resources(panel, options):
    trainer = AutoXGBTrainer(n_trials=1, **options)
    with pytest.raises(ValueError, match=next(iter(options))):
        trainer.fit(panel[["x1", "x2"]], panel.sign)


def test_nonfinite_fold_does_not_advance_pruning_warmup(panel, monkeypatch):
    decisions = []

    def keep(pruner, study, trial):
        decisions.append(trial.last_step)
        return False

    monkeypatch.setattr(optuna.pruners.MedianPruner, "prune", keep)
    trainer = AutoXGBTrainer(time_column="date", n_trials=1, n_splits=5, pruning=True)
    scores = iter([0.4, -np.inf, 0.5, 0.6, 0.7])
    monkeypatch.setattr(trainer, "_score", lambda *args: next(scores))
    trainer.fit(panel.drop(columns="sign"), panel.sign)
    assert decisions == [4]  # three scored folds, one left to skip
    info = trainer.validation_summary()
    assert info["trial_scores"][0]["scores"] == [0.4, None, 0.5, 0.6, 0.7]
    assert info["pbo"]["excluded_trials"] == 1
