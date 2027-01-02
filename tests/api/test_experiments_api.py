"""Validation of POST /api/experiments requests in Studio."""

import pytest
from fastapi.testclient import TestClient

from autoxgb.api.server import create_app
from tests.api._jobs import wait_for_experiment


def _upload_sample_dataset(client: TestClient) -> int:
    csv = "ts,entity,x,y\n" + "".join(
        f"2024-01-{(i % 28) + 1:02d},e{i % 3},{i},{i % 2}\n" for i in range(60)
    )
    response = client.post("/api/datasets", files={"file": ("sample.csv", csv, "text/csv")})
    assert response.status_code == 200
    return response.json()["id"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_trials": 0},
        {"n_trials": -1},
        {"test_size": 0},
        {"test_size": 1},
        {"test_size": 1.5},
        {"task": "clasification"},
    ],
)
def test_create_experiment_rejects_invalid_hyperparameters(tmp_path, overrides):
    with TestClient(create_app(str(tmp_path))) as client:
        dataset_id = _upload_sample_dataset(client)
        payload = {"dataset_id": dataset_id, "target_column": "y", **overrides}
        response = client.post("/api/experiments", json=payload)
        assert response.status_code == 422
        assert client.get("/api/experiments").json() == []


@pytest.mark.parametrize(
    ("overrides", "missing_name"),
    [
        ({"target_column": "nope"}, "nope"),
        ({"target_column": "y", "timestamp_column": "missing_ts"}, "missing_ts"),
        (
            {"target_column": "y", "timestamp_column": "ts", "entity_column": "missing_entity"},
            "missing_entity",
        ),
    ],
)
def test_create_experiment_rejects_missing_dataset_columns(tmp_path, overrides, missing_name):
    with TestClient(create_app(str(tmp_path))) as client:
        dataset_id = _upload_sample_dataset(client)
        payload = {"dataset_id": dataset_id, "n_trials": 1, **overrides}
        response = client.post("/api/experiments", json=payload)
        assert response.status_code == 422
        assert missing_name in response.json()["detail"]
        assert client.get("/api/experiments").json() == []


@pytest.mark.parametrize("task", ["auto", "forecasting", None])
def test_create_experiment_accepts_valid_request(tmp_path, task):
    with TestClient(create_app(str(tmp_path))) as client:
        dataset_id = _upload_sample_dataset(client)
        response = client.post(
            "/api/experiments",
            json={
                "dataset_id": dataset_id,
                "target_column": "y",
                "task": task,
                "n_trials": 1,
                "test_size": 0.2,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "queued"
        client.post(f"/api/train/{body['id']}/cancel")


@pytest.mark.slow
def test_auto_experiment_trains_regressor_on_few_decimal_values(tmp_path):
    csv = "x1,x2,y\n" + "".join(
        f"{i % 11 + 0.5},{(i * 3) % 13},{1.25 + 1.5 * (i % 15):.2f}\n" for i in range(90)
    )
    with TestClient(create_app(str(tmp_path))) as client:
        dataset_resp = client.post(
            "/api/datasets", files={"file": ("decimals.csv", csv, "text/csv")}
        )
        assert dataset_resp.status_code == 200
        dataset_id = dataset_resp.json()["id"]

        created = client.post(
            "/api/experiments",
            json={
                "dataset_id": dataset_id,
                "target_column": "y",
                "task": "auto",
                "n_trials": 1,
                "test_size": 0.2,
            },
        )
        assert created.status_code == 200
        exp_id = created.json()["id"]

        assert wait_for_experiment(client, exp_id) == "completed"
        body = client.get(f"/api/experiments/{exp_id}").json()
        assert body["status"] == "completed", body["message"]
        assert body["task"] == "regression"
