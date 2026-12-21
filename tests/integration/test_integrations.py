"""MLflow and ONNX integrations (skipped when the optional extra is missing)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(3)
    n = 300
    X = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "util": rng.uniform(size=n),
            "late": rng.poisson(0.5, size=n),
            "segment": rng.choice(["a", "b", "c"], size=n),
        }
    )
    y = ((X["util"] + 0.4 * X["late"] + rng.normal(scale=0.3, size=n)) > 0.9).astype(int)
    trainer = AutoXGBTrainer(task="classification", n_trials=2, time_column="date", n_splits=3)
    trainer.fit(X, y)
    return trainer, X, y


@pytest.mark.parametrize("calibration", [None, "sigmoid"])
def test_mlflow_roundtrip(fitted, tmp_path, monkeypatch, calibration):
    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "mlflow-test-only")
    mlflow = pytest.importorskip("mlflow")
    from autoxgb.integrations.mlflow import log_to_mlflow

    trainer, X, y = fitted
    if calibration:
        trainer = AutoXGBTrainer(time_column="date", calibration=calibration, n_trials=1).fit(X, y)
        assert trainer.calibrator_ is not None
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp_id = mlflow.create_experiment("autoxgb-test", artifact_location=(tmp_path / "art").as_uri())
    with mlflow.start_run(experiment_id=exp_id):
        info = log_to_mlflow(trainer, input_example=X.head(3), model_card="# card")

    run = mlflow.get_run(info["run_id"])
    assert run.data.params["validation_strategy"] == "walk_forward"
    assert "holdout_roc_auc" in run.data.metrics
    assert "wf_roc_auc_mean" in run.data.metrics

    model = mlflow.pyfunc.load_model(info["model_uri"])

    artifacts = model.metadata.flavors["python_function"]["artifacts"]
    for name in ("trainer.pkl.sha256", "trainer.pkl.sig"):
        assert any(Path(item["path"]).name == name for item in artifacts.values())
    np.testing.assert_array_equal(np.asarray(model.predict(X)), trainer.predict(X))
    proba = model.predict(X, params={"proba": True})
    assert list(proba.columns) == ["0", "1"]
    np.testing.assert_allclose(proba.to_numpy(), trainer.predict_proba(X))


def test_model_load_from_uri(fitted, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from autoxgb.integrations.mlflow import log_to_mlflow
    from autoxgb import AutoXGBTrainer

    trainer, X, y = fitted
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow_uri.db'}")
    with mlflow.start_run(run_name="uri-test"):
        info = log_to_mlflow(trainer, input_example=X.head(3))

    loaded = AutoXGBTrainer.load_from_uri(info["model_uri"], verify=False)
    np.testing.assert_array_equal(loaded.predict(X), trainer.predict(X))


def test_onnx_parity(fitted, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxmltools")
    from autoxgb.integrations.onnx import export_onnx, onnx_input

    trainer, X, _ = fitted
    path = export_onnx(trainer, tmp_path / "m.onnx")
    sess = ort.InferenceSession(str(path))
    labels, proba = sess.run(None, {"input": onnx_input(trainer, X)})
    p1 = np.array([p[1] for p in proba]) if isinstance(proba, list) else proba[:, 1]
    np.testing.assert_allclose(p1, trainer.predict_proba(X)[:, 1], atol=1e-5)
    np.testing.assert_array_equal(trainer.classes_[labels], trainer.predict(X))


def test_onnx_refuses_to_drop_calibration(fitted, tmp_path):
    from autoxgb.integrations.onnx import export_onnx

    _, X, y = fitted
    trainer = AutoXGBTrainer(time_column="date", calibration="sigmoid", n_trials=1).fit(X, y)
    path = tmp_path / "model.onnx"
    with pytest.raises(ValueError, match="calibrat"):
        export_onnx(trainer, path)
    assert not path.exists()
