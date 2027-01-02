"""Exercise both saved-model entry points and paired uncertainty estimates."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from typer.testing import CliRunner

from autoxgb.cli.main import app
from autoxgb.validation.comparison import (
    Classifier,
    _common_counts,
    _metrics,
    _paired_intervals,
    _times,
    compare_models,
)
from autoxgb.workspace import Workspace


def test_compare_delong_matches_pairwise_wins_with_ties():
    y = np.array([1, 0, 1, 0, 0, 1, 0])
    a = np.array([0.9, 0.5, 0.5, 0.1, 0.4, 0.2, 0.4])
    b = np.array([0.7, 0.2, 0.7, 0.2, 0.1, 0.8, 0.5])
    diff = _paired_intervals(y, a, b, None)

    def wins(scores):
        margin = scores[y == 1, None] - scores[None, y == 0]
        return (margin > 0) + 0.5 * (margin == 0)

    delta = wins(b) - wins(a)
    variance = delta.mean(axis=1).var(ddof=1) / 3 + delta.mean(axis=0).var(ddof=1) / 4
    assert diff["auc"] == pytest.approx(delta.mean())
    assert diff["auc_ci95"] == pytest.approx(
        delta.mean() + norm.ppf([0.025, 0.975]) * np.sqrt(variance)
    )
    errors = (b - y) ** 2 - (a - y) ** 2
    assert diff["brier_ci95"] == pytest.approx(
        errors.mean() + norm.ppf([0.025, 0.975]) * errors.std(ddof=1) / np.sqrt(len(y))
    )
    same = _paired_intervals(y, a, a, None)
    assert same["auc_ci95"] == same["brier_ci95"] == [0, 0]


def test_compare_blocks_keep_repeated_times_and_predictions_paired():
    # Paired rows at each time, including two tied score pairs.
    times = np.repeat(np.arange(8), 2)
    y = np.tile([0, 1], 8)
    a = np.array([0.4, 0.4, 0.1, 0.9, 0.2, 0.7, 0.7, 0.1, 0.2, 0.5, 0.5, 0.3, 0.6, 0.3, 0.2, 0.2])
    b = np.where(y, 0.8, 0.4)
    report = _paired_intervals(y, a, b, times)
    assert report["block_periods"] == 2
    assert report["valid_auc_draws"] == report["draws"]
    # Compare with a literal resampling oracle, not the weighted implementation.
    rng = np.random.default_rng(115)
    drops = []
    for _ in range(report["draws"]):
        starts = rng.integers(8, size=4)
        periods = np.column_stack((starts, (starts + 1) % 8)).ravel()
        index = np.column_stack((2 * periods, 2 * periods + 1)).ravel()
        x = a[index]
        margin = x[y == 1, None] - x[None, y == 0]
        drops.append(1 - ((margin > 0) + 0.5 * (margin == 0)).mean())
    assert report["auc_ci95"] == pytest.approx(np.quantile(drops, [0.025, 0.975]))
    order = np.random.default_rng(11).permutation(len(y))
    shuffled = _paired_intervals(y[order], a[order], b[order], times[order])
    assert shuffled["auc_ci95"] == report["auc_ci95"]
    assert shuffled["brier_ci95"] == pytest.approx(report["brier_ci95"])


@pytest.fixture(scope="module")
def comparison(tmp_path_factory):
    folder = tmp_path_factory.mktemp("compare")
    ws = Workspace(folder)
    rng = np.random.default_rng(115)
    x = rng.normal(size=360)
    data = pd.DataFrame(
        {
            "day": pd.date_range("2021-01-01", periods=360),
            "value": x,
            "outcome": np.where(x > 0, "yes", "no"),
        }
    )
    models = []
    for size, reverse in [(150, False), (150, True)]:
        train = data.iloc[:size].copy()
        if reverse:
            train["outcome"] = train.outcome.map({"yes": "no", "no": "yes"})
        path = folder / ("reverse.csv" if reverse else "train-150.csv")
        train.to_csv(path, index=False)
        meta = ws.train(path, target="outcome", time_column="day", n_trials=1, n_jobs=1, n_splits=2)
        models.append(meta["model_id"])
    holdout = folder / "holdout.csv"
    data.iloc[240:].sample(frac=1, random_state=19).to_csv(holdout, index=False)
    return ws, *models, holdout


def test_times_accepts_consistent_non_iso_dates():
    times = _times(
        pd.DataFrame({"when": ["01/02/2021", "01/03/2021"]}),
        "when",
        numeric=False,
    )
    expected = np.array(["2021-01-02", "2021-01-03"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(times, expected)


def test_compare_workspace_and_cli(comparison, monkeypatch):
    ws, good, bad, holdout = comparison
    monkeypatch.setenv("AUTOXGB_HOME", str(ws.root))
    benchmark = ws.root / "train-150.csv"
    result = ws.compare(bad, good, holdout, target="outcome", benchmark_train=benchmark)
    assert result["rows"] == 120
    assert result["positive_class"] == "yes"
    assert result["models"]["Challenger"]["auc"] > 0.9
    assert result["models"]["Champion"]["auc"] < 0.1
    assert result["models"]["Logistic"]["auc"] > 0.9
    assert result["difference"]["auc_ci95"][0] > 0.7
    assert result["difference"]["brier_ci95"][1] < 0
    assert "120 rows" in result["markdown"]
    assert "realised rate" in result["markdown"]
    assert "2021-08-29 to 2021-12-26" in result["window_check"]
    assert "Challenger minus champion" in result["markdown"]
    assert "Logistic" in result["markdown"]
    runner = CliRunner()
    args = [
        str(holdout),
        "--target",
        "outcome",
        "--time-column",
        "day",
        "--benchmark-train",
        str(benchmark),
    ]
    for pair in [[bad, good], [str(ws.models_dir / k / "model.pkl") for k in (bad, good)]]:
        cli = runner.invoke(app, ["compare", *pair, *args, "--json"])
        assert cli.exit_code == 0, cli.output
        assert json.loads(cli.stdout) == result
    report = runner.invoke(app, ["compare", bad, good, *args])
    assert report.exit_code == 0 and report.stdout.strip() == result["markdown"].strip()


def test_compare_files_allow_unsigned_legacy_models(comparison, monkeypatch):
    ws, good, bad, holdout = comparison
    monkeypatch.setenv("AUTOXGB_HOME", str(ws.root))
    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "test-only")
    models = [ws.models_dir / k / "model.pkl" for k in (bad, good)]
    args = ["compare", *map(str, models), str(holdout), "--target", "outcome"]
    runner = CliRunner()
    rejected = runner.invoke(app, args)
    assert rejected.exit_code == 1
    assert "Missing model signature" in rejected.output
    with pytest.warns(UserWarning, match="unsigned"):
        legacy = runner.invoke(app, [*args, "--allow-unsigned"])
    assert legacy.exit_code == 0, legacy.output
    # The flag covers a missing signature, never a wrong one, for either model.
    for model in models:
        signature = model.with_name(model.name + ".sig")
        signature.write_text("wrong")
        try:
            mismatch = runner.invoke(app, [*args, "--allow-unsigned"])
        finally:
            signature.unlink()
        assert mismatch.exit_code == 1
        assert "Model signature mismatch" in mismatch.output


def test_compare_identity_and_ties(comparison):
    ws, model, _, holdout = comparison
    result = ws.compare(model, model, holdout, target="outcome")
    delta = result["difference"]
    assert delta["auc"] == delta["brier"] == 0
    assert delta["auc_ci95"] == delta["brier_ci95"] == [0, 0]
    assert result["models"]["Challenger"] == result["models"]["Champion"]
    assert result["common_counts"] == {}
    frame = pd.read_csv(holdout)
    scores = ws.load_trainer(model).predict_proba(frame.drop(columns="outcome"))[:, 1]
    flags = scores >= np.quantile(scores, 0.98)
    assert result["models"]["Champion"]["budgets"]["2%"]["flagged"] == flags.sum()


def test_compare_rejects_overlap_with_either_model_and_benchmark(comparison, monkeypatch):
    ws, a, b, holdout = comparison
    monkeypatch.setenv("AUTOXGB_HOME", str(ws.root))
    frame = pd.read_csv(holdout)
    frame.loc[51, "day"] = ws.get_model(b)["manifest"]["time_range"][1][:10]
    overlap = ws.root / "overlap.csv"
    frame.to_csv(overlap, index=False)
    for pair in [(a, b), (b, a)]:
        with pytest.raises(ValueError, match="overlap"):
            ws.compare(*pair, overlap, target="outcome")
    with pytest.raises(ValueError, match="Benchmark training"):
        ws.compare(a, b, holdout, target="outcome", benchmark_train=holdout)
    cli = CliRunner().invoke(app, ["compare", a, b, str(overlap), "--target", "outcome", "--json"])
    assert cli.exit_code == 1
    assert "overlap" in json.loads(cli.stdout)["error"]["message"]


def test_compare_never_silently_drops_outcomes(comparison):
    ws, a, b, holdout = comparison
    frame = pd.read_csv(holdout)
    frame.loc[0, "outcome"] = None
    invalid = ws.root / "missing.csv"
    frame.to_csv(invalid, index=False)
    with pytest.raises(ValueError, match="every row"):
        ws.compare(a, b, invalid, target="outcome")
    with pytest.raises(ValueError, match="target"):
        ws.compare(a, b, holdout, target="other")


def test_compare_common_count_preserves_nominal_ties():
    # The leading two rows tie for the challenger. The champion flags only row 2.
    y = np.array([0, 1, 1] + [0] * 97)
    scores = {
        "Champion": np.array([0.1, 0.2, 0.9] + [0.01] * 97),
        "Challenger": np.array([0.8, 0.8, 0.3] + [0.01] * 97),
    }
    models = {key: _metrics(y, p) for key, p in scores.items()}
    assert models["Champion"]["budgets"]["1%"]["flagged"] == 1
    actual = models["Challenger"]["budgets"]["1%"]
    assert actual == {"flagged": 2, "realised_rate": 0.02, "precision": 0.5, "recall": 0.5}
    common = _common_counts(y, scores, models)["1%"]
    assert common["Champion"] == {
        "flagged": 1,
        "realised_rate": 0.01,
        "precision": 1,
        "recall": 0.5,
    }
    assert common["Challenger"] == {
        "flagged": 1,
        "realised_rate": 0.01,
        "precision": 0,
        "recall": 0,
    }


@pytest.mark.parametrize("which", [0, 1])
def test_compare_requires_both_window_boundaries(comparison, which):
    ws, a, b, path = comparison
    first, second = ws.load_trainer(a), ws.load_trainer(b)
    period = second.manifest["time_range"]
    period[which] = (pd.Timestamp(period[which]) + pd.Timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="windows must match"):
        compare_models(Classifier(first), Classifier(second), pd.read_csv(path), target="outcome")
    second.manifest = None
    with pytest.raises(ValueError, match="recorded training window"):
        compare_models(Classifier(first), Classifier(second), pd.read_csv(path), target="outcome")


def test_compare_undated_and_numeric_windows(comparison):
    ws, a, b, path = comparison
    first, second = ws.load_trainer(a), ws.load_trainer(b)
    pair = (Classifier(first), Classifier(second))
    frame = pd.read_csv(path)
    frame["day"] = np.arange(len(frame)) + 120
    for trainer in (first, second):
        trainer.manifest["time_range"] = [0, 119]
    result = compare_models(*pair, frame, target="outcome")
    assert result["difference"]["method"] == "paired circular block bootstrap"

    for trainer in (first, second):
        trainer.time_column = None
        trainer.manifest["time_range"] = None
    plain = frame.drop(columns="day")
    result = compare_models(*pair, plain, target="outcome")
    assert "DeLong" in result["difference"]["method"]
    assert "could not be checked" in result["window_check"]
    with pytest.raises(ValueError, match="earlier dated"):
        compare_models(*pair, plain, target="outcome", benchmark_train=plain)
    second.classes_ = second.classes_[::-1]
    with pytest.raises(ValueError, match="same class"):
        compare_models(*pair, plain, target="outcome")
