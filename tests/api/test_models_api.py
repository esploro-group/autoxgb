"""Studio API: the /api/models endpoints used by the Models view."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autoxgb import AutoXGBTrainer
from autoxgb.api.server import create_app


@pytest.fixture
def client_with_model(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "income": rng.normal(50, 10, 200),
            "segment": rng.choice(["a", "b"], 200),
        }
    )
    y = pd.Series(np.where(X["income"] > 50, "default", "repaid"), name="target")
    trainer = AutoXGBTrainer(task="classification", n_trials=1, random_seed=0)
    trainer.fit(X, y)
    model_path = tmp_path / "model.pkl"
    trainer.save(model_path)

    app = create_app(data_dir=str(tmp_path / "data"))
    conn = sqlite3.connect(str(tmp_path / "data" / "autoxgb.db"))
    conn.execute(
        "INSERT INTO experiments (name, target_column, task, status) VALUES (?, ?, ?, ?)",
        ("credit", "target", "classification", "completed"),
    )
    conn.execute(
        "INSERT INTO models (name, experiment_id, filepath, task, metrics) VALUES (?, ?, ?, ?, ?)",
        ("Model 1", 1, str(model_path), "classification", json.dumps({"roc_auc": 0.9})),
    )
    conn.commit()
    conn.close()
    return TestClient(app), model_path


def test_list_models_shape(client_with_model):
    client, model_path = client_with_model
    models = client.get("/api/models").json()
    assert len(models) == 1
    m = models[0]
    assert m["id"] == 1
    assert m["experimentId"] == 1
    assert m["experimentName"] == "credit"
    assert m["task"] == "classification"
    assert m["metrics"] == {"roc_auc": 0.9}
    assert m["isActive"] is False
    assert m["fileSize"] == model_path.stat().st_size
    assert m["createdAt"]

    assert client.get("/api/models/1").json() == m
    assert client.get("/api/models/99").status_code == 404


def test_set_active_accepts_json_body(client_with_model):
    client, _ = client_with_model
    r = client.patch("/api/models/1/active", json={"isActive": True})
    assert r.status_code == 200
    assert client.get("/api/models/1").json()["isActive"] is True

    client.patch("/api/models/1/active", json={"isActive": False})
    assert client.get("/api/models/1").json()["isActive"] is False

    # Query-string form still works.
    client.patch("/api/models/1/active?is_active=true")
    assert client.get("/api/models/1").json()["isActive"] is True

    assert client.patch("/api/models/99/active", json={"isActive": True}).status_code == 404


def test_delete_removes_model_checks(client_with_model):
    client, path = client_with_model
    digest = path.with_suffix(".pkl.sha256")
    assert digest.exists()
    assert client.delete("/api/models/1").status_code == 200
    assert not path.exists()
    assert not digest.exists()


def test_download_model(client_with_model):
    client, model_path = client_with_model
    r = client.get("/api/models/1/download")
    assert r.status_code == 200
    assert r.content == model_path.read_bytes()
    assert "autoxgb_model_1.pkl" in r.headers["content-disposition"]


def test_predict_returns_classes_and_probabilities(client_with_model):
    client, _ = client_with_model
    rows = [{"income": 70.0, "segment": "a"}, {"income": 30.0, "segment": "b"}]
    body = client.post("/api/models/1/predict", json={"data": rows}).json()
    assert body["predictions"] == ["default", "repaid"]
    assert body["classes"] == ["default", "repaid"]
    assert len(body["probabilities"]) == 2
    assert all(abs(sum(p) - 1) < 1e-6 for p in body["probabilities"])


def test_predict_rejects_empty_and_bad_input(client_with_model):
    client, _ = client_with_model
    assert client.post("/api/models/1/predict", json={"data": []}).status_code == 422
    r = client.post("/api/models/1/predict", json={"data": [{"unrelated": 1}]})
    assert r.status_code == 422
    assert "Prediction failed" in r.json()["detail"]


def test_worker_tasks_run_end_to_end(tmp_path):
    """The FastWorker task bodies call only APIs that exist."""
    from autoxgb.workers import tasks

    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=120), "c": rng.choice(["a", "b"], 120)})
    df["target"] = (df["x"] > 0).astype(int)
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)

    def body(fn):
        return getattr(fn, "__wrapped__", None) or getattr(fn, "func", None) or fn

    out = body(tasks.train_model_task)(
        experiment_id=1,
        dataset_path=str(csv),
        target_column="target",
        task_type="classification",
        n_trials=1,
        output_dir=str(tmp_path),
    )
    assert out["status"] == "completed"
    assert out["feature_importance"] and out["feature_importance"][0]["kind"] == "gain"

    res = body(tasks.analyze_dataset_task)(dataset_id=1, dataset_path=str(csv))
    assert res["analysis"]["n_rows"] == 120
    assert all({"id", "title", "priority"} <= set(s) for s in res["suggestions"])
