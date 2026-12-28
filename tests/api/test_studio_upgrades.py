"""Exercise Studio upgrades through real SQLite files, CLI commands and the API."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autoxgb.api.server import create_app
from autoxgb.cli.main import app
from tests.api._jobs import wait_for_experiment

runner = CliRunner()


def test_migrate_unversioned_studio_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path.parent)
    create_app(str(tmp_path))
    db = tmp_path / "autoxgb.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        # v0 had the same four tables, but no version marker.
        conn.execute("DROP TABLE training_jobs")
        conn.execute("PRAGMA user_version = 0")
        conn.execute(
            "INSERT INTO datasets (name, filename, filepath) VALUES ('d', 'd.csv', ?)",
            (str(Path(tmp_path.name) / "datasets" / "d.csv"),),
        )
        model = str(tmp_path / "models" / "m.pkl")
        external = str(tmp_path.parent / "other.pkl")
        conn.execute("INSERT INTO experiments (name, model_path) VALUES ('original', ?)", (model,))
        conn.executemany(
            "INSERT INTO models (name, filepath) VALUES (?, ?)",
            [("internal", model), ("external", external)],
        )

    for _ in range(2):
        create_app(str(tmp_path))
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute("PRAGMA user_version").fetchone() == (2,)
            assert conn.execute("SELECT filepath FROM datasets").fetchone() == ("datasets/d.csv",)
            assert conn.execute("SELECT name, model_path FROM experiments").fetchall() == [
                ("original", "models/m.pkl")
            ]
            assert conn.execute("SELECT filepath FROM models ORDER BY id").fetchall() == [
                ("models/m.pkl",),
                (external,),
            ]


def test_refuse_newer_schema_without_changing_it(tmp_path):
    db = tmp_path / "autoxgb.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA user_version = 999")
    with pytest.raises(ValueError, match="newer"):
        create_app(str(tmp_path))
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (999,)
        assert not conn.execute("SELECT name FROM sqlite_master").fetchall()


def test_restore_at_a_different_path(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "studio-test-only")
    source = tmp_path / "original"
    archive = tmp_path / "snapshot.tar.gz"
    target = tmp_path / "restored"
    csv = "x,target\n" + "".join(f"{i},{int(i >= 60)}\n" for i in range(120))
    with TestClient(create_app(str(source))) as client:
        upload = client.post("/api/datasets", files={"file": ("data.csv", csv, "text/csv")})
        dataset = f"/api/datasets/{upload.json()['id']}"
        preview = client.get(dataset).json()["preview"]
        run = client.post(
            "/api/experiments",
            json={"dataset_id": upload.json()["id"], "target_column": "target", "n_trials": 1},
        )
        assert wait_for_experiment(client, run.json()["id"]) == "completed"
        experiment = f"/api/experiments/{run.json()['id']}"
        assert client.get(experiment).json()["status"] == "completed"
        model = f"/api/models/{client.get('/api/models').json()[0]['id']}"
        rows = {"data": [{"x": 1}, {"x": 111}]}
        result = client.post(model + "/predict", json=rows).json()["predictions"]

    with closing(sqlite3.connect(source / "autoxgb.db")) as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("UPDATE experiments SET name = 'in WAL'")
        db.commit()
        backup = runner.invoke(app, ["backup", "--data-dir", str(source), "--out", str(archive)])
        assert backup.exit_code == 0, backup.output

    companions = sorted((source / "models").glob("*.pkl.*"))
    assert [file.suffix for file in companions] == [".sha256", ".sig"]
    checks = {file.name: file.read_bytes() for file in companions}
    source.rename(tmp_path / "offline")
    restore = runner.invoke(app, ["restore", str(archive), "--data-dir", str(target)])
    assert restore.exit_code == 0, restore.output
    for name, data in checks.items():
        assert (target / "models" / name).read_bytes() == data
    with closing(sqlite3.connect(target / "autoxgb.db")) as db:
        assert db.execute("SELECT filepath FROM datasets").fetchone()[0].startswith("datasets/")
        saved = db.execute("SELECT filepath FROM models").fetchone()[0]
        assert saved.startswith("models/")
        assert db.execute("SELECT model_path FROM experiments").fetchone() == (saved,)
    with TestClient(create_app(str(target))) as client:
        assert client.get(dataset).json()["preview"] == preview
        assert client.get(experiment).json()["name"] == "in WAL"
        assert client.get(experiment + "/model-card").status_code == 200
        assert client.get(model + "/download").status_code == 200
        assert client.post(model + "/predict", json=rows).json()["predictions"] == result

    marker = target / "keep.txt"
    marker.write_text("local")
    assert runner.invoke(app, ["restore", str(archive), "--data-dir", str(target)]).exit_code != 0
    assert marker.read_text() == "local"


def test_backup_requires_a_database(tmp_path):
    archive = tmp_path / "empty.tar.gz"
    result = runner.invoke(app, ["backup", "--data-dir", str(tmp_path), "--out", str(archive)])
    assert result.exit_code == 1
    assert "No Studio database" in result.output
    assert not archive.exists()
    assert not (tmp_path / "autoxgb.db").exists()


def test_backup_refuses_an_existing_archive(tmp_path):
    source = tmp_path / "source"
    create_app(str(source))
    archive = tmp_path / "existing.tar.gz"
    archive.write_bytes(b"old")
    result = runner.invoke(app, ["backup", "--data-dir", str(source), "--out", str(archive)])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert archive.read_bytes() == b"old"


def test_invalid_restore_leaves_no_partial_directory(tmp_path):
    archive = tmp_path / "incomplete.tar.gz"
    archive.write_bytes(b"incomplete")
    target = tmp_path / "restored"
    result = runner.invoke(app, ["restore", str(archive), "--data-dir", str(target)])
    assert result.exit_code == 1
    assert "Restore failed" in result.output
    assert not target.exists()
