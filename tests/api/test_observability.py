"""Studio operational signals on disposable installations."""

import json
import sqlite3
import tempfile
import time
from contextlib import closing
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from autoxgb.api.server import create_app
from tests.api._jobs import wait_for_experiment


def test_ready_requires_existing_database_and_recovers(tmp_path):
    data = tmp_path / "data #1"
    with TestClient(create_app(str(data))) as client:
        files = set(data.iterdir())
        assert client.get("/ready").status_code == 200
        assert set(data.iterdir()) == files
        db = data / "autoxgb.db"
        saved = db.rename(data / "saved")
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert not db.exists()  # A probe must not create an empty replacement.
        db.write_bytes(b"not a database")
        assert client.get("/ready").status_code == 503
        saved.replace(db)
        assert client.get("/ready").status_code == 200


def test_ready_requires_writable_data_directory(tmp_path, monkeypatch):
    with TestClient(create_app(str(tmp_path))) as client:

        def deny_write(*args, **kwargs):
            assert kwargs["dir"] == tmp_path.resolve()
            raise PermissionError("private storage path")

        monkeypatch.setattr(tempfile, "NamedTemporaryFile", deny_write)
        response = client.get("/ready")
        assert response.status_code == 503
        assert "private storage path" not in response.text
        assert client.get("/health").status_code == 200


def test_request_ids_and_json_logs(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AUTOXGB_LOG_FORMAT", "json")
    with TestClient(create_app(str(tmp_path)), raise_server_exceptions=False) as client:
        capsys.readouterr()
        r = client.get("/api/models?token=private-query", headers={"X-Request-ID": "example-42"})
        assert r.headers["x-request-id"] == "example-42"
        missing = client.get("/private-path")
        generated = UUID(missing.headers["x-request-id"])
        assert generated.version == 4
        bad = client.get("/health", headers={"X-Request-ID": "a" * 300})
        assert UUID(bad.headers["x-request-id"]) != generated
        invalid = client.get("/health", headers={"X-Request-ID": "do not log this"})
        assert UUID(invalid.headers["x-request-id"]).version == 4
        (tmp_path / "autoxgb.db").rename(tmp_path / "saved")
        (tmp_path / "autoxgb.db").mkdir()
        failure = client.get("/api/models", headers={"X-Request-ID": "db-down"})
        assert failure.status_code == 500
        assert failure.headers["x-request-id"] == "db-down"

    logs = capsys.readouterr().err
    assert "private-" not in logs
    rows = [json.loads(line) for line in logs.splitlines()]
    assert [row["request_id"] for row in rows] == [
        response.headers["x-request-id"] for response in (r, missing, bad, invalid, failure)
    ]
    assert all({"time", "level", "logger", "message", "job_id"} <= row.keys() for row in rows)
    assert "500" in rows[-1]["message"]


def test_metrics_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOXGB_METRICS", raising=False)
    with TestClient(create_app(str(tmp_path))) as client:
        assert client.get("/metrics").status_code == 404


def test_metrics_are_optional_and_local_to_each_app(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_METRICS", "1")
    pytest.importorskip("prometheus_client")
    with TestClient(create_app(str(tmp_path / "first"))) as client:
        client.get("/api/models/12345")
        client.get("/api/models/67890")
        client.get("/unmatched-12345")
        result = client.get("/metrics")
        assert result.status_code == 200
        assert result.headers["content-type"].startswith("text/plain")
        assert "/api/models/12345" not in result.text and "/api/models/67890" not in result.text
        assert "/unmatched-12345" not in result.text
        assert (
            'autoxgb_requests_total{route="/api/models/{model_id}",status="404"} 2.0' in result.text
        )
        assert (
            'autoxgb_request_duration_seconds_count{route="/api/models/{model_id}"} 2.0'
            in result.text
        )

    with TestClient(create_app(str(tmp_path / "second"))) as other:
        assert "/api/models/" not in other.get("/metrics").text


def test_ready_does_not_migrate_or_accept_read_only_database(tmp_path, monkeypatch):
    data = tmp_path / "studio"
    with TestClient(create_app(str(data))) as client:
        with closing(sqlite3.connect(data / "autoxgb.db")) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            db.execute("PRAGMA user_version = 0")
            response = client.get("/ready")
            assert response.status_code == 503 and "schema" in response.json()["detail"]
            assert db.execute("PRAGMA user_version").fetchone()[0] == 0
            db.execute(f"PRAGMA user_version = {version}")
        connect = sqlite3.connect

        def read_only(*args, **kwargs):
            conn = connect(*args, **kwargs)
            conn.execute("PRAGMA query_only = ON")
            return conn

        monkeypatch.setattr(sqlite3, "connect", read_only)
        assert client.get("/ready").status_code == 503
        assert client.get("/health").status_code == 200
        data.rename(tmp_path / "offline")
        assert client.get("/ready").status_code == 503
        assert not data.exists()


@pytest.mark.slow
def test_job_signals_and_prediction_metrics(tmp_path, monkeypatch, capsys):
    pytest.importorskip("prometheus_client")
    monkeypatch.setenv("AUTOXGB_LOG_FORMAT", "json")
    monkeypatch.setenv("AUTOXGB_METRICS", "1")
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    with TestClient(create_app(str(tmp_path))) as client:
        csv = "x,target\n" + "".join(f"{i},{int(i >= 60)}\n" for i in range(120))
        bad_csv = "x,private-column\n1,0\n"
        upload = client.post("/api/datasets", files={"file": ("private-data.csv", csv, "text/csv")})
        bad_upload = client.post(
            "/api/datasets", files={"file": ("private-bad.csv", bad_csv, "text/csv")}
        )
        runs = (
            (upload.json()["id"], "target", "fit-1"),
            (bad_upload.json()["id"], "private-column", "fit-2"),
        )
        for dataset_id, target, request_id in runs:
            r = client.post(
                "/api/experiments",
                headers={"X-Request-ID": request_id},
                json={"dataset_id": dataset_id, "target_column": target, "n_trials": 1},
            )
            assert r.is_success
            expected = "completed" if target == "target" else "failed"
            assert wait_for_experiment(client, r.json()["id"]) == expected
        model = client.get("/api/models").json()[0]
        result = client.post(
            f"/api/models/{model['id']}/predict",
            json={"data": [{"x": 12, "unused": "private-value"}]},
        )
        assert result.is_success
        # The reaper publishes final metrics after the worker exits.
        deadline = time.monotonic() + 30
        while True:
            text = client.get("/metrics").text
            if 'autoxgb_training_jobs_total{status="failed"} 1.0' in text:
                break
            assert time.monotonic() < deadline, text
            time.sleep(0.1)
        assert 'autoxgb_training_jobs_total{status="completed"} 1.0' in text
        assert 'autoxgb_training_jobs_total{status="failed"} 1.0' in text
        assert "autoxgb_trial_duration_seconds_count 1.0" in text
        assert "autoxgb_predictions_total 1.0" in text
        assert "autoxgb_prediction_duration_seconds_count 1.0" in text
    logs = capsys.readouterr().err
    assert "private-" not in logs
    jobs = [r for r in map(json.loads, logs.splitlines()) if r["job_id"] is not None]
    assert [(r["request_id"], r["job_id"], r["message"]) for r in jobs] == [
        ("fit-1", 1, "Training running"),
        ("fit-1", 1, "Training completed"),
        ("fit-2", 2, "Training running"),
        ("fit-2", 2, "Training failed"),
    ]
