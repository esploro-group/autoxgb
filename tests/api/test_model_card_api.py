"""Studio model cards use the fitted encoder and the recorded fit time."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from autoxgb.api.server import create_app
from tests.api._jobs import wait_for_experiment


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(data_dir=str(tmp_path))) as session:
        yield session


def test_studio_model_card(tmp_path, client):
    csv = "segment,income,target\n" + "".join(
        f"{'abc'[i % 3]},{i},{int(i >= 60)}\n" for i in range(120)
    )
    dataset = client.post("/api/datasets", files={"file": ("data.csv", csv, "text/csv")})
    experiment = client.post(
        "/api/experiments",
        json={"dataset_id": dataset.json()["id"], "target_column": "target", "n_trials": 1},
    )
    assert wait_for_experiment(client, experiment.json()["id"]) == "completed"
    url = f"/api/experiments/{experiment.json()['id']}"
    run = client.get(url).json()
    assert run["status"] == "completed", run["message"]
    card = client.get(f"{url}/model-card").json()["markdown"]
    assert "**Input columns:** 2 (1 categorical, 1 numerical)" in card
    assert "**Features after encoding:** 4" in card
    assert "Number of Features" not in card
    assert "Total Features" not in card
    assert "**Saved format:** pickle" in card
    assert "## Reproducibility" in card
    assert "Training data SHA-256" in card
    duration = run["config"]["training_seconds"]
    assert duration > 0
    assert f"**Training Duration:** {duration:.2f}s" in card
    assert datetime.fromisoformat(run["completed_at"]).utcoffset() == timedelta(0)

    # Older runs have timestamps from different clocks and no measured duration.
    del run["config"]["training_seconds"]
    with closing(sqlite3.connect(tmp_path / "autoxgb.db")) as db:
        db.execute(
            "UPDATE experiments SET config = ? WHERE id = ?",
            (json.dumps(run["config"]), run["id"]),
        )
        db.commit()
    assert "Training Duration" not in client.get(f"{url}/model-card").json()["markdown"]


def test_studio_period_split_and_card(tmp_path, client):
    csv = "day,x,target\n" + "".join(f"2026-01-{i // 4 + 1:02d},{i},{i % 2}\n" for i in range(120))
    data = client.post("/api/datasets", files={"file": ("panel.csv", csv, "text/csv")})
    params = {
        "dataset_id": data.json()["id"],
        "target_column": "target",
        "n_trials": 1,
        "timestamp_column": "day",
        "split_by": "period",
        "gap": 2,
    }
    assert client.post("/api/experiments", json={**params, "split_by": "week"}).status_code == 422
    experiment = client.post("/api/experiments", json=params)
    assert wait_for_experiment(client, experiment.json()["id"]) == "completed"
    url = f"/api/experiments/{experiment.json()['id']}"
    run = client.get(url).json()
    assert run["status"] == "completed", run["message"]
    info = run["config"]["validation"]
    assert info["strategy"] == "walk_forward"
    assert info["split_by"] == "period"
    assert info["train_period"][1].startswith("2026-01-22")
    assert info["holdout_period"][0].startswith("2026-01-25")
    card = client.get(f"{url}/model-card").json()["markdown"]
    assert "split by period: 30 dates" in card
    assert "20.0% of observed timestamps" in card
    for fold in info["folds"]:
        assert fold["train_end"] in card
        assert fold["test_start"] in card
        assert fold["test_end"] in card
    assert all(date in card for date in info["holdout_period"])


def test_studio_purged_kfold_and_card(client):
    csv = "day,x,target\n" + "".join(f"{i // 4},{i},{i % 2}\n" for i in range(120))
    data = client.post("/api/datasets", files={"file": ("panel.csv", csv, "text/csv")})
    params = {
        "dataset_id": data.json()["id"],
        "target_column": "target",
        "timestamp_column": "day",
        "split_by": "period",
        "cv": "purged_kfold",
        "label_horizon": 2,
        "embargo": 1,
        "n_trials": 1,
    }
    experiment = client.post("/api/experiments", json=params)
    assert wait_for_experiment(client, experiment.json()["id"]) == "completed"
    url = f"/api/experiments/{experiment.json()['id']}"
    info = client.get(url).json()["config"]["validation"]
    assert info["strategy"] == "purged_kfold"
    # The last two labels before the holdout reach into it. Each period has four rows.
    assert info["train_period"] == [0, 21]
    assert info["holdout_period"] == [24, 29]
    assert info["folds"][0]["embargoed_rows"] == 4
    card = client.get(f"{url}/model-card").json()["markdown"]
    assert "### Purged k-fold" in card
    assert "### Walk-forward" not in card


@pytest.mark.parametrize(
    "options",
    [
        {"cv": "unknown"},
        {"cv": "purged_kfold", "timestamp_column": None},
        {"cv": "purged_kfold", "label_horizon": -1},
        {"cv": "purged_kfold", "embargo": -1},
        {"label_horizon": 1},
        {"embargo": 1},
    ],
)
def test_studio_rejects_invalid_cv_before_queueing(client, options):
    params = {"dataset_id": 1, "target_column": "target", "timestamp_column": "day"}
    assert client.post("/api/experiments", json={**params, **options}).status_code == 422


@pytest.mark.parametrize("gap, excluded", [(0, 24), ("1D", 23)])
def test_entity_exclusions_on_studio_card(tmp_path, client, gap, excluded):
    csv = "day,account,x,target\n" + "".join(
        f"2026-01-{1+i//4:02d},{i if i%4 else -1},{i},{i%2}\n" for i in range(120)
    )
    data = client.post("/api/datasets", files={"file": ("panel.csv", csv, "text/csv")})
    params = {
        "dataset_id": data.json()["id"],
        "target_column": "target",
        "n_trials": 1,
        "entity_column": "account",
    }
    assert client.post("/api/experiments", json=params).status_code == 422
    if gap:
        for invalid in ("NaT", "-1D", "nonsense"):
            request = dict(params, timestamp_column="day", gap=invalid)
            assert client.post("/api/experiments", json=request).status_code == 422
    params.update(timestamp_column="day", split_by="period", gap=gap)
    experiment = client.post("/api/experiments", json=params)
    assert wait_for_experiment(client, experiment.json()["id"]) == "completed"
    url = f"/api/experiments/{experiment.json()['id']}"
    run = client.get(url).json()
    assert run["status"] == "completed", run["message"]
    info = run["config"]["validation"]
    assert info["holdout_exclusions"] == {"excluded_rows": excluded, "excluded_entities": 1}
    card = client.get(f"{url}/model-card").json()["markdown"]
    assert f"{excluded} training rows" in card
    if gap:
        assert "gap=1D" in card
        assert info["train_period"][1].startswith("2026-01-23")
    for fold in info["folds"]:
        assert f"{fold['excluded_rows']} training rows" in card
        # One returning account per day, counted only after the time cutoff.
        days = datetime.fromisoformat(fold["test_start"]).day - 1 - int(bool(gap))
        assert fold["excluded_rows"] == days
        assert fold["train_rows"] == days * 3
        assert fold["excluded_entities"] == 1
    assert card.count("1 distinct ID") == len(info["folds"]) + 1
