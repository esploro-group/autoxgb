"""In-memory tests for the governed MCP server (autoxgb.governance.mcp)."""

from __future__ import annotations
from typing import Any

import hashlib

import json
import multiprocessing as mp
from functools import partial
from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace

import anyio
import pytest

pytest.importorskip("mcp")

import autoxgb.governance.mcp as governance_mcp  # noqa: E402
from autoxgb.governance.mcp import create_governed_server  # noqa: E402
from autoxgb._jobs import Worker, _Stopped  # noqa: E402
from autoxgb.governance import GovernedExperiment  # noqa: E402
import autoxgb.governance.experiment as experiment_module  # noqa: E402
from autoxgb.governance.experiment import (  # noqa: E402
    governed_fit_staging_dir,
    reserve_governed_fit_number,
)
from autoxgb.governance.ledger import ExperimentLedger  # noqa: E402
from autoxgb.governance.holdout import HoldoutSealedError  # noqa: E402
from autoxgb.mcp_server import Job  # noqa: E402
from autoxgb.workspace import Workspace  # noqa: E402
from tests.unit.test_governance import LEAKS, credit_frame  # noqa: E402

TOOLS = {
    "start_experiment",
    "list_governed_experiments",
    "check_leakage",
    "fit",
    "experiment_report",
    "unseal_holdout",
    "model_card",
}


@asynccontextmanager
async def client_for(server):
    try:
        from mcp.client.client import Client

        async with Client(server) as client:
            yield client
    finally:
        jobs = getattr(server, "_autoxgb_jobs", None)
        if jobs is not None:
            jobs.runner.close()


def _payload(result) -> dict:
    assert not (getattr(result, "is_error", None) or getattr(result, "isError", None))
    sc = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if sc:
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


async def _fit_result(client, args: dict) -> dict:
    accepted = _payload(await client.call_tool("fit", args))
    if "job_id" not in accepted:
        return accepted
    with anyio.fail_after(300):
        while True:
            job = _payload(await client.call_tool("get_job", {"job_id": accepted["job_id"]}))
            if job["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                assert job["result"] is not None
                return job["result"]
            await anyio.sleep(0.05)


def _hold_worker(started, release, job):
    job.progress({"trial": 1})
    started.set()
    if not release.wait(180):
        raise RuntimeError("Timed out waiting for release")
    job.finish(lambda _db: None, {"released": True})


def _stage_fake_model(workspace, job_id: str, model_id: str) -> tuple[Path, str]:
    model_dir = governed_fit_staging_dir(workspace, job_id) / "models" / model_id
    model_dir.mkdir(parents=True)
    model_bytes = f"model artifact for {job_id}".encode()
    (model_dir / "model.pkl").write_bytes(model_bytes)
    (model_dir / "meta.json").write_text(
        json.dumps(
            {
                "model_id": model_id,
                "name": model_id,
                "created_at": "2027-01-01T00:00:00+00:00",
                "task": "classification",
                "target": "default",
                "time_column": "application_date",
                "metrics": {},
                "manifest": None,
                "validation": {},
            }
        ),
        encoding="utf-8",
    )
    return model_dir, hashlib.sha256(model_bytes).hexdigest()


def _completed_job_payload(
    experiment: GovernedExperiment, job_id: str, model_id: str, model_sha256: str
) -> tuple[dict, dict]:
    plan = {
        "experiment_id": experiment.experiment_id,
        "fit": 1,
        "params": {"n_trials": 1},
        "data": {"sha256": "b" * 64, "n_rows": 10, "n_columns": 2, "columns": ["x", "y"]},
    }
    fields = {
        "fit": 1,
        "model_id": model_id,
        "model_sha256": model_sha256,
        "params": plan["params"],
        "data": plan["data"],
        "features": ["x"],
        "dropped_columns": [],
        "acknowledged": {},
        "leakage_warnings": [],
        "metrics": {
            "development_validation": None,
            "development_validation_label": None,
            "walk_forward_mean": None,
        },
        "after_unseal": False,
        "job_id": job_id,
    }
    public = {
        "ok": True,
        "experiment_id": experiment.experiment_id,
        "fit": 1,
        "model_id": model_id,
        "metrics": {},
        "features": ["x"],
        "leakage_warnings": [],
        "after_unseal": False,
    }
    params = {
        "experiment_id": experiment.experiment_id,
        "_governed_fit": {
            "experiment_id": experiment.experiment_id,
            "fit": 1,
            "plan": plan,
        },
    }
    result = {
        "_governed_fit": fields,
        "_public_result": public,
        "model_id": model_id,
    }
    return params, result


def _insert_terminal_job(jobs, job_id: str, params: dict, status: str, result=None):
    with sqlite3.connect(jobs.workspace.root / "jobs.db") as db:
        db.execute(
            """INSERT INTO training_jobs(job_id,params,status,created_at,result)
               VALUES (?,?,?,'now',?)""",
            (
                job_id,
                json.dumps(params),
                status,
                json.dumps(result) if result is not None else None,
            ),
        )


def _append_test_fit(experiment, job_id: str, fit_no: int, model_id: str):
    _, result = _completed_job_payload(experiment, job_id, model_id, "a" * 64)
    fields = dict(result["_governed_fit"])
    fields.pop("job_id")
    fields["fit"] = fit_no
    return experiment.ledger.append_terminal_once("fit", job_id=job_id, **fields)


def _reserve_fit_number_concurrently(
    db_path, ledger_path, experiment_id, job_id, gate, terminal_gate, output
):
    gate.wait(180)
    with sqlite3.connect(db_path, timeout=30) as db:
        db.execute("BEGIN IMMEDIATE")
        fit_no = reserve_governed_fit_number(
            db, experiment_id, job_id, ExperimentLedger(ledger_path)
        )
        db.commit()
    terminal_gate.wait(180)
    ExperimentLedger(ledger_path).append_terminal_once(
        "fit_failed",
        job_id="shared-terminal",
        fit=3,
        params={"n_trials": 1},
        data={"sha256": "1" * 64, "n_rows": 1, "n_columns": 2, "columns": ["x", "y"]},
        error="synthetic failure",
    )
    output.put(fit_no)


@pytest.mark.parametrize("crash_state", ["before_ledger", "after_ledger", "after_publish"])
def test_governed_fit_publication_reconciles_crash_windows(
    tmp_path: Path, monkeypatch, crash_state
):
    monkeypatch.setattr(Workspace, "_refresh_artefact", lambda self, model_id: None)
    frame = credit_frame().drop(columns=LEAKS)
    data = tmp_path / "credit.csv"
    frame.to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    job_id = f"governed-crash-{crash_state}"
    model_id = f"model-{crash_state}"
    staged_model, model_sha256 = _stage_fake_model(ws, job_id, model_id)
    params, result = _completed_job_payload(exp, job_id, model_id, model_sha256)
    destination = ws.models_dir / model_id

    assert ws.list_models() == []
    if crash_state in {"after_ledger", "after_publish"}:
        exp.ledger.append_terminal_once(
            "fit",
            job_id=job_id,
            **{key: value for key, value in result["_governed_fit"].items() if key != "job_id"},
        )
    if crash_state == "after_publish":
        staged_model.rename(destination)

    if crash_state == "before_ledger":
        append = ExperimentLedger.append_terminal_once

        def verify_before_publication(ledger, event, *, job_id, **fields):
            if event == "fit" and ledger.path == exp.ledger.path:
                assert not destination.exists()
                assert staged_model.is_dir()
            return append(ledger, event, job_id=job_id, **fields)

        monkeypatch.setattr(ExperimentLedger, "append_terminal_once", verify_before_publication)

    _insert_terminal_job(jobs, job_id, params, "completed", result)
    try:
        if crash_state == "before_ledger":
            barrier = threading.Barrier(3)
            errors = []

            def finalize_concurrently():
                try:
                    barrier.wait()
                    jobs.runner._notify_terminal(job_id)
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=finalize_concurrently) for _ in range(2)]
            for thread in threads:
                thread.start()
            barrier.wait()
            for thread in threads:
                thread.join(10)
                assert not thread.is_alive()
            assert not errors
        else:
            jobs.runner._notify_terminal(job_id)
            jobs.runner._notify_terminal(job_id)

        final = jobs.get(job_id).view()
        assert final["status"] == "completed"
        assert final["result"]["ok"] is True
        assert final["result"]["model_id"] == model_id
        assert [entry["job_id"] for entry in exp.ledger.entries("fit")] == [job_id]
        assert exp.ledger.entries("fit_failed") == []
        assert exp.ledger.verify() == []
        assert [model["model_id"] for model in ws.list_models()] == [model_id]
        assert not governed_fit_staging_dir(ws, job_id).exists()

        holdout = frame.loc[frame["application_date"] >= "2019-12-01"]
        with pytest.raises(HoldoutSealedError):
            ws._scoring_guard(model_id, holdout, labelled=True, source="predict")
    finally:
        jobs.runner.close()


def test_governed_finalization_retries_transient_publication_error(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Workspace, "_refresh_artefact", lambda self, model_id: None)
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    job_id = "governed-transient-finalization"
    staged_model, model_sha256 = _stage_fake_model(ws, job_id, "model-transient")
    params, result = _completed_job_payload(exp, job_id, "model-transient", model_sha256)
    _insert_terminal_job(jobs, job_id, params, "completed", result)

    original_publish = governance_mcp.publish_governed_model
    publish_calls = 0

    def fail_publication_once(*args, **kwargs):
        nonlocal publish_calls
        publish_calls += 1
        if publish_calls == 1:
            raise OSError("transient publication failure")
        return original_publish(*args, **kwargs)

    monkeypatch.setattr(governance_mcp, "publish_governed_model", fail_publication_once)
    restarted_server = None
    original_runner_closed = False

    def read_public_job():
        with sqlite3.connect(ws.root / "jobs.db") as db:
            db.row_factory = sqlite3.Row
            stored = dict(
                db.execute("SELECT * FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
            )
        stored.pop("experiment_id")
        for field in ("params", "progress", "result"):
            if stored[field] is not None:
                stored[field] = json.loads(stored[field])
        return Job(**stored).view()

    try:
        assert jobs.runner._notify_terminal(job_id) is False
        assert len(exp.ledger.entries("fit")) == 1
        assert exp.ledger.entries("fit_failed") == []
        assert ws.list_models() == []
        assert staged_model.is_dir()
        assert read_public_job()["result"] is None

        assert jobs.runner._notify_terminal(job_id) is True
        final = jobs.get(job_id).view()
        assert final["result"]["ok"] is True
        assert len(exp.ledger.entries("fit")) == 1
        assert exp.ledger.entries("fit_failed") == []
        assert [model["model_id"] for model in ws.list_models()] == ["model-transient"]
        assert not staged_model.exists()
        assert publish_calls == 2
        jobs.runner.records()
        assert publish_calls == 2
        jobs.runner.close()
        original_runner_closed = True

        restarted_server = create_governed_server(ws)
        restarted_jobs = restarted_server._autoxgb_jobs
        assert restarted_jobs.get(job_id).view()["result"]["ok"] is True
        restarted_jobs.runner.records()
        assert publish_calls == 2
    finally:
        if not original_runner_closed:
            jobs.runner.close()
        if restarted_server is not None:
            restarted_server._autoxgb_jobs.runner.close()


def test_existing_fit_ledger_without_artifact_is_finalized_as_error(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    job_id = "governed-finalization-artifact-missing"
    params, result = _completed_job_payload(exp, job_id, "missing-model", "d" * 64)
    exp.ledger.append_terminal_once(
        "fit",
        job_id=job_id,
        **{key: value for key, value in result["_governed_fit"].items() if key != "job_id"},
    )
    _insert_terminal_job(jobs, job_id, params, "completed", result)

    try:
        assert jobs.runner._notify_terminal(job_id) is True
        final = jobs.get(job_id).view()
        assert final["result"]["ok"] is False
        assert final["result"]["error"]["code"] == "FIT_FINALIZATION_FAILED"
        assert len(exp.ledger.entries("fit")) == 1
        assert exp.ledger.entries("fit_failed") == []
        assert ws.list_models() == []
        with sqlite3.connect(ws.root / "jobs.db") as db:
            stored_result = json.loads(
                db.execute("SELECT result FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()[
                    0
                ]
            )
        assert stored_result["_governed_finalized"] is True
    finally:
        jobs.runner.close()


def test_finalization_conflict_preserves_staged_model(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    job_id = "governed-conflicting-published-artifact"
    model_id = "conflicting-model"
    staged_model, model_sha256 = _stage_fake_model(ws, job_id, model_id)
    params, result = _completed_job_payload(exp, job_id, model_id, model_sha256)
    exp.ledger.append_terminal_once(
        "fit",
        job_id=job_id,
        **{key: value for key, value in result["_governed_fit"].items() if key != "job_id"},
    )
    destination = ws.models_dir / model_id
    destination.mkdir()
    (destination / "model.pkl").write_bytes(b"conflicting artifact")
    (destination / "meta.json").write_text(json.dumps({"model_id": model_id}), encoding="utf-8")
    _insert_terminal_job(jobs, job_id, params, "completed", result)

    try:
        assert jobs.runner._notify_terminal(job_id) is True
        final = jobs.get(job_id).view()
        assert final["result"]["ok"] is False
        assert final["result"]["error"]["code"] == "FIT_FINALIZATION_FAILED"
        assert len(exp.ledger.entries("fit")) == 1
        assert exp.ledger.entries("fit")[0]["job_id"] == job_id
        assert exp.ledger.entries("fit_failed") == []
        assert (staged_model / "model.pkl").is_file()
        assert (staged_model / "model.pkl").read_bytes() == (
            f"model artifact for {job_id}".encode()
        )
        assert (destination / "model.pkl").read_bytes() == b"conflicting artifact"
    finally:
        jobs.runner.close()


def test_worker_staging_survives_until_ledger_finalization(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Workspace, "_refresh_artefact", lambda self, model_id: None)
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    plan = exp.prepare_fit(n_trials=1, drop_columns=LEAKS)
    job_id = "governed-worker-staging"
    model_id = "model-worker-staging"

    def fake_train(training_workspace, *args, **kwargs):
        model_dir = training_workspace.models_dir / model_id
        model_dir.mkdir()
        (model_dir / "model.pkl").write_bytes(b"worker staged model")
        (model_dir / "meta.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "input_columns": ["income"],
                    "metrics": {},
                    "validation": {},
                    "walk_forward": {},
                }
            ),
            encoding="utf-8",
        )
        return {
            "model_id": model_id,
            "input_columns": ["income"],
            "metrics": {},
            "validation": {},
            "walk_forward": {},
        }

    monkeypatch.setattr(Workspace, "train", fake_train)

    class CapturingWorker:
        def __init__(self):
            self.job_id = job_id
            self.result = None

        def progress(self, values):
            pass

        def finish(self, publish, result):
            publish(None)
            self.result = result

    worker = CapturingWorker()
    exp.execute_prepared_fit(plan, 1, job=worker)
    stage_root = governed_fit_staging_dir(ws, job_id)
    assert stage_root.is_dir()
    assert ws.list_models() == []
    assert worker.result["_governed_fit"]["job_id"] == job_id

    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    params = {
        "experiment_id": exp.experiment_id,
        "_governed_fit": {"experiment_id": exp.experiment_id, "fit": 1, "plan": plan},
    }
    _insert_terminal_job(jobs, job_id, params, "completed", worker.result)
    try:
        jobs.runner._notify_terminal(job_id)
        assert [model["model_id"] for model in ws.list_models()] == [model_id]
        assert [entry["job_id"] for entry in exp.ledger.entries("fit")] == [job_id]
        assert not stage_root.exists()
    finally:
        jobs.runner.close()


def test_cancelled_governed_fit_discards_staged_model(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Workspace, "_refresh_artefact", lambda self, model_id: None)
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    job_id = "governed-cancelled-publication"
    staged_model, model_sha256 = _stage_fake_model(ws, job_id, "model-cancelled")
    params, _ = _completed_job_payload(exp, job_id, "model-cancelled", model_sha256)
    _insert_terminal_job(jobs, job_id, params, "cancelled")
    try:
        jobs.runner._notify_terminal(job_id)
        final = jobs.get(job_id).view()
        assert final["status"] == "cancelled"
        assert final["result"]["error"]["code"] == "FIT_FAILED"
        assert exp.ledger.entries("fit") == []
        assert [entry["job_id"] for entry in exp.ledger.entries("fit_failed")] == [job_id]
        assert ws.list_models() == []
        assert not staged_model.exists()
        assert exp.ledger.verify() == []
    finally:
        jobs.runner.close()


def test_completed_governed_fit_without_artifact_is_not_success(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Workspace, "_refresh_artefact", lambda self, model_id: None)
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    job_id = "governed-missing-artifact"
    params, result = _completed_job_payload(exp, job_id, "model-missing", "c" * 64)
    _insert_terminal_job(jobs, job_id, params, "completed", result)
    try:
        jobs.runner._notify_terminal(job_id)
        final = jobs.get(job_id).view()
        assert final["status"] == "completed"
        assert final["result"]["error"]["code"] == "FIT_FAILED"
        assert exp.ledger.entries("fit") == []
        assert [entry["job_id"] for entry in exp.ledger.entries("fit_failed")] == [job_id]
        assert ws.list_models() == []
    finally:
        jobs.runner.close()


def test_synchronous_governed_fit_publishes_after_ledger_entry(tmp_path: Path, monkeypatch):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)

    def fake_train(training_workspace, *args, **kwargs):
        assert training_workspace.models_dir != ws.models_dir
        model_id = "synchronous-staged-model"
        model_dir = training_workspace.models_dir / model_id
        model_dir.mkdir()
        (model_dir / "model.pkl").write_bytes(b"synchronous model")
        meta = {
            "model_id": model_id,
            "input_columns": ["income"],
            "metrics": {},
            "validation": {},
            "walk_forward": {},
        }
        (model_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    monkeypatch.setattr(Workspace, "train", fake_train)
    append = ExperimentLedger.append_terminal_once

    def verify_before_publication(ledger, event, *, job_id, **fields):
        if event == "fit" and ledger.path == exp.ledger.path:
            assert ws.list_models() == []
        return append(ledger, event, job_id=job_id, **fields)

    monkeypatch.setattr(ExperimentLedger, "append_terminal_once", verify_before_publication)
    result = exp.fit(n_trials=1, drop_columns=LEAKS)
    assert result["ok"] is True
    assert [model["model_id"] for model in ws.list_models()] == [result["model_id"]]


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_synchronous_governed_fit_cleans_staging_without_masking_failure(
    tmp_path: Path, monkeypatch, cleanup_fails: bool
):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    job_id = "synchronous-training-failure"
    monkeypatch.setattr(experiment_module.uuid, "uuid4", lambda: SimpleNamespace(hex=job_id))
    stage_root = governed_fit_staging_dir(ws, job_id)

    def fail_training(*args, **kwargs):
        assert stage_root.is_dir()
        raise RuntimeError("sentinel training failure")

    monkeypatch.setattr(Workspace, "train", fail_training)
    if cleanup_fails:

        def fail_cleanup(path):
            raise PermissionError("sentinel cleanup failure")

        monkeypatch.setattr(experiment_module.shutil, "rmtree", fail_cleanup)

    with pytest.raises(RuntimeError, match="sentinel training failure"):
        exp.fit(n_trials=1, drop_columns=LEAKS)

    assert stage_root.exists() is cleanup_fails
    assert exp.ledger.entries("fit") == []
    assert [entry["job_id"] for entry in exp.ledger.entries("fit_failed")] == [job_id]


def test_synchronous_governed_fit_preserves_staging_after_ledger_append(
    tmp_path: Path, monkeypatch
):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    job_id = "synchronous-publication-failure"
    monkeypatch.setattr(experiment_module.uuid, "uuid4", lambda: SimpleNamespace(hex=job_id))

    def fake_train(training_workspace, *args, **kwargs):
        model_id = "synchronous-recoverable-model"
        model_dir = training_workspace.models_dir / model_id
        model_dir.mkdir()
        (model_dir / "model.pkl").write_bytes(b"recoverable model")
        meta = {
            "model_id": model_id,
            "input_columns": ["income"],
            "metrics": {},
            "validation": {},
            "walk_forward": {},
        }
        (model_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    def fail_publication(*args, **kwargs):
        raise OSError("sentinel publication failure")

    monkeypatch.setattr(Workspace, "train", fake_train)
    monkeypatch.setattr(experiment_module, "publish_governed_model", fail_publication)
    stage_root = governed_fit_staging_dir(ws, job_id)

    with pytest.raises(OSError, match="sentinel publication failure"):
        exp.fit(n_trials=1, drop_columns=LEAKS)

    fit_entries = exp.ledger.entries("fit")
    assert [entry["job_id"] for entry in fit_entries] == [job_id]
    staged_model = stage_root / "models" / "synchronous-recoverable-model" / "model.pkl"
    assert staged_model.is_file()
    assert ws.list_models() == []


def test_governed_tools_end_to_end(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    server = create_governed_server(ws)

    async def run() -> None:
        async with client_for(server) as client:
            tools = await client.list_tools()
            assert TOOLS <= {t.name for t in tools.tools}
            assert {"get_job", "list_jobs", "cancel_job"} <= {t.name for t in tools.tools}
            listing = next(t for t in tools.tools if t.name == "list_governed_experiments")
            schema = getattr(listing, "output_schema", None) or listing.outputSchema
            item = schema["properties"]["experiments"]["items"]
            if "$ref" in item:
                item = schema["$defs"][item["$ref"].split("/")[-1]]
            assert {"holdout_state", "ledger_intact", "fits", "fit_attempts"} <= item[
                "properties"
            ].keys()

            async def call(name: str, **args) -> dict:
                return _payload(await client.call_tool(name, args))

            refused = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
            )
            assert refused["ok"] is False
            assert refused["error"]["code"] == "HOLDOUT_REQUIRED"
            assert refused["error"]["next_actions"]

            exp = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
            )
            eid = exp["experiment_id"]

            leaks = await call("check_leakage", experiment_id=eid)
            assert leaks["columns_to_drop"] == LEAKS

            blocked = await call("fit", experiment_id=eid, n_trials=1)
            assert blocked["error"]["code"] == "LEAKAGE_DETECTED"
            drop = blocked["error"]["details"]["columns_to_drop"]

            fit = await _fit_result(
                client,
                {"experiment_id": eid, "n_trials": 1, "n_splits": 2, "drop_columns": drop},
            )
            assert fit["ok"] and fit["ledger"]["fit_attempts"] == 2
            (fit_entry,) = GovernedExperiment(eid, ws).ledger.entries("fit")
            assert fit_entry["data"]["n_rows"] == exp["development_rows"]
            assert fit_entry["job_id"]

            (sealed,) = (await call("list_governed_experiments"))["experiments"]
            assert sealed["holdout"] == exp["holdout"]
            assert sealed["holdout_state"] == "sealed"
            assert sealed["fits"] == 1 and sealed["fit_attempts"] == 2

            card_before = await call("model_card", experiment_id=eid, model_id=fit["model_id"])
            assert "Holdout state: sealed" in card_before["markdown"]

            oot = await call(
                "unseal_holdout",
                experiment_id=eid,
                model_id=fit["model_id"],
                reason="only fit",
            )
            assert oot["metrics"]["rows"] == 66
            again = await call(
                "unseal_holdout",
                experiment_id=eid,
                model_id=fit["model_id"],
                reason="again",
            )
            assert again["error"]["code"] == "HOLDOUT_ALREADY_UNSEALED"

            report = await call("experiment_report", experiment_id=eid)
            assert report["counts"]["fits"] == 1 and report["holdout"]["state"] == "unsealed"

            listed = await call("list_governed_experiments")
            assert [e["experiment_id"] for e in listed["experiments"]] == [eid]
            assert listed["experiments"][0] == {**sealed, "holdout_state": "unsealed"}

            plain = await call("start_experiment", path=str(data), target="default")
            rows = (await call("list_governed_experiments"))["experiments"]
            assert len(rows) == 2
            entries = {e["experiment_id"]: e for e in rows}
            assert entries[eid] == listed["experiments"][0]
            other = entries[plain["experiment_id"]]
            assert other["holdout_state"] is None
            assert other["fits"] == other["fit_attempts"] == 0

            unknown = await call("experiment_report", experiment_id="nope")
            assert unknown["error"]["code"] == "UNKNOWN_EXPERIMENT"

    anyio.run(run)


@pytest.mark.parametrize(
    "status",
    ["queued", "running", "cancelling", "completed", "failed", "cancelled", "interrupted"],
)
def test_unseal_refuses_active_or_unfinalized_governed_fits(tmp_path: Path, status: str):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    server = create_governed_server(ws)
    job_id = f"governed-pending-{status}"
    params = {"_governed_fit": {"experiment_id": exp.experiment_id, "fit": 1, "plan": {}}}
    _insert_terminal_job(server._autoxgb_jobs, job_id, params, status)

    async def run() -> None:
        async with client_for(server) as client:
            result = _payload(
                await client.call_tool(
                    "unseal_holdout",
                    {
                        "experiment_id": exp.experiment_id,
                        "model_id": "not-evaluated",
                        "reason": "The unseal must be blocked before evaluation",
                    },
                )
            )
        assert result["ok"] is False
        assert result["error"]["code"] == "GOVERNED_FITS_PENDING"
        assert result["error"]["details"]["jobs"] == [{"job_id": job_id, "status": status}]
        assert result["error"]["next_actions"]

    try:
        anyio.run(run)
        assert exp.holdout.is_sealed
    finally:
        server._autoxgb_jobs.runner.close()


def test_unseal_ignores_unrelated_and_finalized_jobs_and_returns_current_counts(
    tmp_path: Path, monkeypatch
):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    unrelated = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    success_id, failure_id = "finalized-fit", "finalized-failure"
    _append_test_fit(exp, success_id, 1, "finalized-model")
    exp.ledger.append_terminal_once(
        "fit_failed",
        job_id=failure_id,
        fit=2,
        params={"n_trials": 1},
        data={"sha256": "b" * 64, "n_rows": 10, "n_columns": 2, "columns": ["x", "y"]},
        error="synthetic failure",
    )
    _insert_terminal_job(
        jobs,
        success_id,
        {"_governed_fit": {"experiment_id": exp.experiment_id, "fit": 1, "plan": {}}},
        "completed",
        {"_governed_finalized": True, "public": {"ok": True}},
    )
    _insert_terminal_job(
        jobs,
        failure_id,
        {"_governed_fit": {"experiment_id": exp.experiment_id, "fit": 2, "plan": {}}},
        "failed",
        {"_governed_finalized": True, "public": {"ok": False}},
    )
    _insert_terminal_job(
        jobs,
        "unrelated-governed-fit",
        {"_governed_fit": {"experiment_id": unrelated.experiment_id, "fit": 1, "plan": {}}},
        "running",
    )
    _insert_terminal_job(
        jobs, "ordinary-running-job", {"experiment_id": exp.experiment_id}, "running"
    )
    monkeypatch.setattr(
        GovernedExperiment,
        "_evaluator",
        lambda self, model_id, *, unsealing=False: lambda frame: {"rows": len(frame)},
    )

    async def run() -> None:
        async with client_for(server) as client:
            result = _payload(
                await client.call_tool(
                    "unseal_holdout",
                    {
                        "experiment_id": exp.experiment_id,
                        "model_id": "finalized-model",
                        "reason": "Selected on completed development results",
                    },
                )
            )
        assert result["ok"] is True
        assert result["metrics"]["rows"] == exp.spec["holdout"]["rows"]
        assert result["ledger"]["fits"] == 1
        assert result["ledger"]["fit_attempts"] == 2

    try:
        anyio.run(run)
        assert exp.report()["counts"]["fits"] == 1
        assert exp.report()["counts"]["fit_attempts"] == 2
        assert not exp.holdout.is_sealed
    finally:
        jobs.runner.close()


def test_fit_acceptance_and_unseal_serialize_and_snapshot_after_unseal(tmp_path: Path, monkeypatch):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    _append_test_fit(exp, "preexisting-finalist", 1, "race-model")
    plan = exp.prepare_fit(n_trials=1, n_splits=2, drop_columns=LEAKS)
    assert plan["after_unseal"] is False

    def reuse_prepared_plan(self, **kwargs):
        assert self.experiment_id == exp.experiment_id
        return dict(plan)

    monkeypatch.setattr(GovernedExperiment, "prepare_fit", reuse_prepared_plan)

    monkeypatch.setattr(jobs.runner, "_dispatch", lambda: None)
    evaluation_started, release_unseal = threading.Event(), threading.Event()
    unseal_done, submission_done = threading.Event(), threading.Event()
    lock_attempted = threading.Event()
    outcomes: dict[str, Any] = {}
    unseal_thread = None
    submit_thread = None

    def blocked_evaluator(self, model_id, *, unsealing=False):
        def evaluate(frame):
            evaluation_started.set()
            if not release_unseal.wait(60):
                raise TimeoutError("Test did not release unseal evaluation")
            return {"rows": len(frame)}

        return evaluate

    monkeypatch.setattr(GovernedExperiment, "_evaluator", blocked_evaluator)

    def unseal():
        try:
            outcomes["unseal"] = exp.unseal("race-model", "Selected on development results")
        except BaseException as exc:
            outcomes["unseal_error"] = exc
        finally:
            unseal_done.set()

    try:
        unseal_thread = threading.Thread(target=unseal)
        unseal_thread.start()
        assert evaluation_started.wait(30)

        real_lock_factory = governance_mcp.governed_fit_unseal_lock

        def observe_lock(workspace, experiment_id):
            lock = real_lock_factory(workspace, experiment_id)

            class ObservedLock:
                def __enter__(self):
                    lock_attempted.set()
                    lock.acquire()
                    return lock

                def __exit__(self, exc_type, exc_value, traceback):
                    lock.release()

            return ObservedLock()

        monkeypatch.setattr(governance_mcp, "governed_fit_unseal_lock", observe_lock)

        def accept_fit():
            try:

                async def call_fit():
                    from mcp.client.client import Client

                    async with Client(server) as client:
                        outcomes["accepted"] = _payload(
                            await client.call_tool(
                                "fit",
                                {
                                    "experiment_id": exp.experiment_id,
                                    "n_trials": 1,
                                    "n_splits": 2,
                                    "drop_columns": LEAKS,
                                },
                            )
                        )

                anyio.run(call_fit)
            except BaseException as exc:
                outcomes["submit_error"] = exc
            finally:
                submission_done.set()

        submit_thread = threading.Thread(target=accept_fit)
        submit_thread.start()
        assert lock_attempted.wait(30)
        assert not submission_done.wait(0.5)

        release_unseal.set()
        assert unseal_done.wait(30)
        assert submission_done.wait(30)
        unseal_thread.join()
        submit_thread.join()
        assert "unseal_error" not in outcomes
        assert "submit_error" not in outcomes
        assert outcomes["unseal"]["ok"] is True
        accepted = outcomes["accepted"]
        assert accepted["job_id"]
        assert accepted["status"] == "queued"
        with sqlite3.connect(ws.root / "jobs.db") as db:
            params = json.loads(
                db.execute(
                    "SELECT params FROM training_jobs WHERE job_id=?",
                    (accepted["job_id"],),
                ).fetchone()[0]
            )
        assert params["_governed_fit"]["plan"]["after_unseal"] is True
        assert jobs.runner.cancel(accepted["job_id"]) == "cancelled"
    finally:
        release_unseal.set()
        if unseal_thread is not None:
            unseal_thread.join(30)
        if submit_thread is not None:
            submit_thread.join(30)
        jobs.runner.close()


def test_fit_returns_job_id_while_queued_and_cancellation_is_counted(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_MCP_WORKERS", "1")
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    context = mp.get_context("spawn")
    started, release = context.Event(), context.Event()
    blocker = jobs.runner.submit(partial(_hold_worker, started, release), {})
    assert started.wait(180)

    async def run() -> None:
        async with client_for(server) as client:
            exp = _payload(
                await client.call_tool(
                    "start_experiment",
                    {
                        "path": str(data),
                        "target": "default",
                        "time_column": "application_date",
                        "holdout_start": "2019-12-01",
                    },
                )
            )
            args = {
                "experiment_id": exp["experiment_id"],
                "n_trials": 1,
                "n_splits": 2,
                "drop_columns": LEAKS,
            }
            first = _payload(await client.call_tool("fit", args))
            second = _payload(await client.call_tool("fit", args))
            assert first["job_id"] and second["job_id"]
            assert first["status"] == second["status"] == "queued"
            assert not release.is_set()
            with sqlite3.connect(ws.root / "jobs.db") as db:
                fits = db.execute(
                    "SELECT fit FROM governed_fit_attempts WHERE experiment_id=? ORDER BY fit",
                    (exp["experiment_id"],),
                ).fetchall()
            assert fits == [(1,), (2,)]

            for accepted in (first, second):
                cancelled = _payload(
                    await client.call_tool("cancel_job", {"job_id": accepted["job_id"]})
                )
                assert cancelled["status"] == "cancelled"
                assert cancelled["result"]["error"]["code"] == "FIT_FAILED"

            ledger = GovernedExperiment(exp["experiment_id"], ws).ledger
            failures = ledger.entries("fit_failed")
            assert [entry["fit"] for entry in failures] == [1, 2]
            assert {entry["job_id"] for entry in failures} == {
                first["job_id"],
                second["job_id"],
            }

            release.set()
            with anyio.fail_after(60):
                while (
                    _payload(await client.call_tool("get_job", {"job_id": blocker}))["status"]
                    != "completed"
                ):
                    await anyio.sleep(0.05)

    try:
        anyio.run(run)
    finally:
        release.set()
        jobs.runner.close()


def test_running_fit_cancellation_is_finalized_once(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    context = mp.get_context("spawn")
    started, release = context.Event(), context.Event()
    attempt = {"experiment_id": exp.experiment_id, "fit": None}
    plan = {
        "experiment_id": exp.experiment_id,
        "params": {"n_trials": 1},
        "data": {"sha256": "d" * 64, "n_rows": 10, "n_columns": 2, "columns": ["x", "y"]},
    }
    params = {"_governed_fit": {"experiment_id": exp.experiment_id, "fit": None, "plan": plan}}

    def reserve(db, job_id):
        fit_no = reserve_governed_fit_number(db, exp.experiment_id, job_id, exp.ledger)
        attempt["fit"] = fit_no
        params["_governed_fit"]["fit"] = fit_no

    job_id = jobs.runner.submit(
        partial(_hold_worker, started, release),
        params,
        prepare_job=reserve,
        job_id="governed-running-cancel",
    )
    assert started.wait(180)

    async def run() -> None:
        async with client_for(server) as client:
            cancelling = _payload(await client.call_tool("cancel_job", {"job_id": job_id}))
            assert cancelling["status"] == "cancelling"
            release.set()
            with anyio.fail_after(60):
                while True:
                    final = _payload(await client.call_tool("get_job", {"job_id": job_id}))
                    if final["status"] == "cancelled":
                        break
                    await anyio.sleep(0.05)
            assert final["result"]["error"]["code"] == "FIT_FAILED"
            (failure,) = exp.ledger.entries("fit_failed")
            assert failure["fit"] == attempt["fit"] == 1
            assert failure["job_id"] == job_id
            assert exp.ledger.verify() == []

    try:
        anyio.run(run)
    finally:
        release.set()
        jobs.runner.close()


def test_cancellation_completion_race_has_one_terminal_event(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(Workspace, "_refresh_artefact", lambda self, model_id: None)
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    job_id = "governed-completion-cancel-race"
    _, model_sha256 = _stage_fake_model(ws, job_id, "model-race")
    plan = {
        "experiment_id": exp.experiment_id,
        "params": {"n_trials": 1},
        "data": {"sha256": "e" * 64, "n_rows": 10, "n_columns": 2, "columns": ["x", "y"]},
    }
    attempt = {"experiment_id": exp.experiment_id, "fit": None, "plan": plan}
    params = {"_governed_fit": attempt}
    fields = {
        "fit": None,
        "model_id": "model-race",
        "model_sha256": model_sha256,
        "params": plan["params"],
        "data": plan["data"],
        "features": ["x"],
        "dropped_columns": [],
        "acknowledged": {},
        "leakage_warnings": [],
        "metrics": {},
        "after_unseal": False,
        "job_id": job_id,
    }
    public = {
        "ok": True,
        "experiment_id": exp.experiment_id,
        "fit": None,
        "model_id": fields["model_id"],
        "metrics": {},
        "features": ["x"],
        "leakage_warnings": [],
        "after_unseal": False,
    }
    result = {"_governed_fit": fields, "_public_result": public, "model_id": fields["model_id"]}
    with sqlite3.connect(ws.root / "jobs.db") as db:
        db.execute("BEGIN IMMEDIATE")
        fit_no = reserve_governed_fit_number(db, exp.experiment_id, job_id, exp.ledger)
        attempt["fit"] = fields["fit"] = public["fit"] = plan["fit"] = fit_no
        db.execute(
            """INSERT INTO training_jobs(job_id,params,status,created_at)
               VALUES (?,?,'running','now')""",
            (job_id, json.dumps(params)),
        )
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    worker = Worker(ws.root / "jobs.db", job_id, reader)
    try:
        gate = threading.Barrier(3)
        cancel_result, thread_errors = [], []

        def finish():
            try:
                gate.wait()
                worker.finish(lambda _db: None, result)
            except _Stopped:
                pass
            except Exception as exc:
                thread_errors.append(exc)

        def cancel():
            try:
                gate.wait()
                cancel_result.append(jobs.runner.cancel(job_id))
            except Exception as exc:
                thread_errors.append(exc)

        threads = [threading.Thread(target=cancel), threading.Thread(target=finish)]
        for thread in threads:
            thread.start()
        gate.wait()
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()
        assert not thread_errors
        if cancel_result == ["cancelling"]:
            jobs.runner._reap(job_id)
        jobs.runner._notify_terminal(job_id)

        final = jobs.get(job_id).view()
        fits = exp.ledger.entries("fit")
        failures = exp.ledger.entries("fit_failed")
        assert len(fits) + len(failures) == 1
        if final["status"] == "completed":
            assert len(fits) == 1 and not failures
            assert final["result"]["ok"] is True
            assert cancel_result == ["completed"]
        else:
            assert final["status"] == "cancelled"
            assert not fits and len(failures) == 1
            assert final["result"]["error"]["code"] == "FIT_FAILED"
            assert cancel_result == ["cancelling"]
        assert exp.ledger.verify() == []
    finally:
        reader.close()
        writer.close()
        jobs.runner.close()


def test_accepted_fit_rechecks_source_fingerprint(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    server = create_governed_server(ws)
    jobs = server._autoxgb_jobs
    context = mp.get_context("spawn")
    started, release = context.Event(), context.Event()
    blocker = jobs.runner.submit(partial(_hold_worker, started, release), {})
    assert started.wait(180)

    async def run() -> None:
        async with client_for(server) as client:
            exp = _payload(
                await client.call_tool("start_experiment", {"path": str(data), "target": "default"})
            )
            accepted = _payload(
                await client.call_tool(
                    "fit",
                    {
                        "experiment_id": exp["experiment_id"],
                        "n_trials": 1,
                        "drop_columns": LEAKS,
                    },
                )
            )
            assert accepted["job_id"] and accepted["status"] == "queued"
            changed = credit_frame()
            changed.loc[0, "income"] += 1
            changed.to_csv(data, index=False)
            release.set()

            with anyio.fail_after(180):
                while True:
                    final = _payload(
                        await client.call_tool("get_job", {"job_id": accepted["job_id"]})
                    )
                    if final["status"] in {"failed", "cancelled", "interrupted"}:
                        break
                    await anyio.sleep(0.05)
            assert final["status"] == "failed"
            assert final["result"]["error"]["code"] == "FIT_FAILED"
            assert (
                "data file changed since the experiment started"
                in final["result"]["error"]["message"]
            )
            failures = GovernedExperiment(exp["experiment_id"], ws).ledger.entries("fit_failed")
            assert len(failures) == 1
            assert failures[0]["job_id"] == accepted["job_id"]

            with anyio.fail_after(60):
                while (
                    _payload(await client.call_tool("get_job", {"job_id": blocker}))["status"]
                    != "completed"
                ):
                    await anyio.sleep(0.05)

    try:
        anyio.run(run)
    finally:
        release.set()
        jobs.runner.close()


def test_concurrent_fit_number_reservations_are_distinct(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    exp = GovernedExperiment.start(data, "default", workspace=Workspace(tmp_path / "ws"))
    context = mp.get_context("spawn")
    gate = context.Barrier(3, timeout=180)
    terminal_gate = context.Barrier(3, timeout=180)
    output = context.Queue()
    db_path = exp.workspace.root / "jobs.db"
    processes = [
        context.Process(
            target=_reserve_fit_number_concurrently,
            args=(db_path, exp.ledger.path, exp.experiment_id, job_id, gate, terminal_gate, output),
        )
        for job_id in ("concurrent-fit-a", "concurrent-fit-b")
    ]
    for process in processes:
        process.start()
    gate.wait()
    terminal_gate.wait()
    fit_numbers = sorted(output.get(timeout=60) for _ in processes)
    for process in processes:
        process.join(60)
        assert process.exitcode == 0
    assert fit_numbers == [1, 2]
    (terminal,) = exp.ledger.entries("fit_failed")
    assert terminal["job_id"] == "shared-terminal"
    assert exp.ledger.verify() == []


@pytest.mark.parametrize("event_written_first", [False, True])
def test_completed_job_reconciles_exactly_once_after_restart(
    tmp_path: Path, monkeypatch, event_written_first: bool
):
    monkeypatch.setattr(Workspace, "_refresh_artefact", lambda self, model_id: None)
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    job_id = "governed-crash-window"
    _, model_sha256 = _stage_fake_model(ws, job_id, "model-crash-window")
    fields = {
        "fit": 1,
        "model_id": "model-crash-window",
        "model_sha256": model_sha256,
        "params": {"n_trials": 1},
        "data": {"sha256": "b" * 64, "n_rows": 10, "n_columns": 2, "columns": ["x", "y"]},
        "features": ["x"],
        "dropped_columns": [],
        "acknowledged": {},
        "leakage_warnings": [],
        "metrics": {},
        "after_unseal": False,
        "job_id": job_id,
    }
    if event_written_first:
        exp.ledger.append_terminal_once(
            "fit", job_id=job_id, **{k: v for k, v in fields.items() if k != "job_id"}
        )
    public = {
        "ok": True,
        "experiment_id": exp.experiment_id,
        "fit": 1,
        "model_id": fields["model_id"],
        "metrics": {},
        "features": ["x"],
        "leakage_warnings": [],
        "after_unseal": False,
    }
    params = {
        "experiment_id": exp.experiment_id,
        "_governed_fit": {
            "experiment_id": exp.experiment_id,
            "fit": 1,
            "plan": {"params": fields["params"], "data": fields["data"]},
        },
    }
    result = {
        "_governed_fit": fields,
        "_public_result": public,
        "model_id": fields["model_id"],
    }
    first = create_governed_server(ws)
    first._autoxgb_jobs.runner.close()
    assert ws.list_models() == []
    with sqlite3.connect(ws.root / "jobs.db") as db:
        db.execute("""CREATE TABLE governed_fit_attempts(
                   job_id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, fit INTEGER NOT NULL,
                   UNIQUE(experiment_id, fit)
               )""")
        db.execute(
            """INSERT INTO training_jobs(job_id,params,status,created_at,result)
               VALUES (?,?, 'completed', 'now', ?)""",
            (job_id, json.dumps(params), json.dumps(result)),
        )
        db.execute(
            "INSERT INTO governed_fit_attempts(job_id,experiment_id,fit) VALUES (?,?,1)",
            (job_id, exp.experiment_id),
        )

    restarted = create_governed_server(ws)
    try:
        final = restarted._autoxgb_jobs.get(job_id).view()
        assert final["status"] == "completed"
        assert final["result"]["ok"] is True
        fits = exp.ledger.entries("fit")
        assert [entry["job_id"] for entry in fits] == [job_id]
        assert exp.ledger.verify() == []
        assert restarted._autoxgb_jobs.get(job_id).view()["result"] == final["result"]
    finally:
        restarted._autoxgb_jobs.runner.close()


def test_interrupted_fit_is_finalized_once_on_restart(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(data, "default", workspace=ws)
    job_id = "governed-interrupted"
    staged_model, _ = _stage_fake_model(ws, job_id, "model-interrupted")
    plan = {
        "experiment_id": exp.experiment_id,
        "params": {"n_trials": 1},
        "data": {"sha256": "c" * 64, "n_rows": 10, "n_columns": 2, "columns": ["x", "y"]},
    }
    params = {"_governed_fit": {"experiment_id": exp.experiment_id, "fit": 1, "plan": plan}}
    first = create_governed_server(ws)
    first._autoxgb_jobs.runner.close()
    with sqlite3.connect(ws.root / "jobs.db") as db:
        db.execute("""CREATE TABLE governed_fit_attempts(
                   job_id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL, fit INTEGER NOT NULL,
                   UNIQUE(experiment_id, fit)
               )""")
        db.execute(
            """INSERT INTO training_jobs(job_id,params,status,created_at)
               VALUES (?,?,'running','now')""",
            (job_id, json.dumps(params)),
        )
        db.execute(
            "INSERT INTO governed_fit_attempts(job_id,experiment_id,fit) VALUES (?,?,1)",
            (job_id, exp.experiment_id),
        )

    restarted = create_governed_server(ws)
    try:
        final = restarted._autoxgb_jobs.get(job_id).view()
        assert final["status"] == "interrupted"
        assert final["result"]["error"]["code"] == "FIT_FAILED"
        assert len(exp.ledger.entries("fit_failed")) == 1
        assert exp.ledger.entries("fit_failed")[0]["job_id"] == job_id
        assert exp.ledger.verify() == []
        assert ws.list_models() == []
        assert not staged_model.exists()
    finally:
        restarted._autoxgb_jobs.runner.close()


def test_failed_fit_returns_the_recorded_error(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        str(data),
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    params = dict(n_trials=1, n_splits=2, drop_columns=LEAKS, monotone_constraints={"region": 1})

    # Python callers still see the original training exception.
    with pytest.raises(ValueError, match="Constrained feature 'region'") as exc:
        exp.fit(**params)
    assert type(exc.value) is ValueError

    async def run() -> None:
        async with client_for(create_governed_server(ws)) as client:
            args = {"experiment_id": exp.experiment_id}
            # A leakage refusal counts as an attempt but does not take a fit number.
            blocked = _payload(await client.call_tool("fit", args))
            assert blocked["error"]["code"] == "LEAKAGE_DETECTED"

            accepted = _payload(await client.call_tool("fit", {**args, **params}))
            assert accepted["job_id"]
            with anyio.fail_after(180):
                while True:
                    job = _payload(
                        await client.call_tool("get_job", {"job_id": accepted["job_id"]})
                    )
                    if job["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                        break
                    await anyio.sleep(0.05)
            result = job["result"]
            assert result["ok"] is False
            error = result["error"]
            assert error["code"] == "FIT_FAILED"
            first, second = exp.ledger.entries("fit_failed")
            assert first["fit"] == 1
            assert error["details"]["fit"] == second["fit"] == 2
            assert error["message"] == second["error"] == f"ValueError: {exc.value}"
            assert any("counted" in action for action in error["next_actions"])

            report = _payload(await client.call_tool("experiment_report", args))
            listed = _payload(await client.call_tool("list_governed_experiments", {}))
            (entry,) = listed["experiments"]
            assert entry["fit_attempts"] == report["counts"]["fit_attempts"] == 3
            assert entry["fits"] == report["counts"]["fits"] == 0
            assert report["holdout"]["state"] == "sealed"

    anyio.run(run)


def test_governed_fit_reports_groups_only_after_unseal(tmp_path: Path):
    frame = credit_frame()
    frame.loc[334:, "region"] = ["oot_only"] * 60 + ["small_group"] * 6
    data = tmp_path / "credit.csv"
    frame.to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")

    async def run() -> None:
        async with client_for(create_governed_server(ws)) as client:

            async def call(name: str, **args) -> dict:
                return _payload(await client.call_tool(name, args))

            exp = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
            )
            eid = exp["experiment_id"]
            check = await call(
                "check_leakage", experiment_id=eid, evaluation_only_columns=["region"]
            )
            fit = await _fit_result(
                client,
                {
                    "experiment_id": eid,
                    "n_trials": 1,
                    "n_splits": 2,
                    "drop_columns": check["columns_to_drop"],
                    "evaluation_only_columns": ["region"],
                    "min_group_size": 7,
                },
            )
            assert fit["ok"] and "region" not in fit["features"]
            (entry,) = GovernedExperiment(eid, ws).ledger.entries("fit")
            assert entry["params"]["evaluation_only_columns"] == ["region"]
            assert entry["params"]["min_group_size"] == 7
            model = dict(experiment_id=eid, model_id=fit["model_id"])
            before = await call("model_card", **model)
            assert before["inventory"]["governance"]["evaluation_only_columns"] == ["region"]
            assert "oot_only" not in json.dumps(before)
            assert "Holdout group metrics" not in before["markdown"]
            await call("unseal_holdout", **model, reason="Selected on development rows")
            card = await call("model_card", **model)
            assert "| oot_only | 60 |" in card["markdown"]
            assert "small_group" not in json.dumps(card)
            again = await call("unseal_holdout", **model, reason="Again")
            assert again["error"]["code"] == "HOLDOUT_ALREADY_UNSEALED"

    anyio.run(run)


def test_list_governed_experiments_ledger_intact(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    data = tmp_path / "credit.csv"
    credit_frame().to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    server = create_governed_server(ws)

    async def run() -> None:
        async with client_for(server) as client:

            async def call(name: str, **args) -> dict:
                return _payload(await client.call_tool(name, args))

            res = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
            )
            eid = res["experiment_id"]

            listing = await call("list_governed_experiments")
            exp_item = next(e for e in listing["experiments"] if e["experiment_id"] == eid)
            assert exp_item["ledger_intact"] is True

            ledger_path = tmp_path / "ws" / "experiments" / eid / "ledger.jsonl"
            original_text = ledger_path.read_text(encoding="utf-8")

            # 1. Tampered entry -> ledger_intact: false
            lines = original_text.splitlines()
            tampered = json.loads(lines[0])
            tampered["target"] = "tampered_target"
            lines[0] = json.dumps(tampered)
            ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            listing_tampered = await call("list_governed_experiments")
            exp_item_tampered = next(
                e for e in listing_tampered["experiments"] if e["experiment_id"] == eid
            )
            assert exp_item_tampered["ledger_intact"] is False

            # 2. Corrupted non-JSON line -> ledger_intact: false
            ledger_path.write_text("not json\n", encoding="utf-8")
            listing_corrupt = await call("list_governed_experiments")
            exp_item_corrupt = next(
                e for e in listing_corrupt["experiments"] if e["experiment_id"] == eid
            )
            assert exp_item_corrupt["ledger_intact"] is False

            # 3. Deleted/missing ledger -> ledger_intact: false
            ledger_path.unlink()
            listing_deleted = await call("list_governed_experiments")
            exp_item_deleted = next(
                e for e in listing_deleted["experiments"] if e["experiment_id"] == eid
            )
            assert exp_item_deleted["ledger_intact"] is False

    anyio.run(run)


def test_entity_disjoint_mcp(tmp_path):
    frame = credit_frame()
    frame["customer"] = "same"
    data = tmp_path / "panel.csv"
    frame.to_csv(data, index=False)
    server = create_governed_server(Workspace(tmp_path / "ws"))

    async def run():
        async with client_for(server) as client:
            started = _payload(
                await client.call_tool(
                    "start_experiment",
                    {
                        "path": str(data),
                        "target": "default",
                        "time_column": "application_date",
                        "holdout_start": "2019-12-01",
                        "entity_column": "customer",
                        "entity_disjoint": True,
                        "id_columns": LEAKS,
                    },
                )
            )
            args = {"experiment_id": started["experiment_id"]}
            result = _payload(await client.call_tool("fit", args))
            assert result["error"]["code"] == "LEAKAGE_DETECTED"
            (finding,) = result["error"]["details"]["findings"]
            assert finding["code"] == "entity_overlap"
            report = _payload(await client.call_tool("experiment_report", args))
            assert report["holdout"]["entity_overlap"]["share"] == 1.0
            assert report["holdout"]["state"] == "sealed"

    anyio.run(run)


def test_availability_over_mcp(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    data = tmp_path / "credit.csv"
    credit_frame().drop(columns=LEAKS).to_csv(data, index=False)
    server = create_governed_server(Workspace(tmp_path / "ws"))

    async def run() -> None:
        async with client_for(server) as client:

            async def call(name: str, **args) -> dict:
                return _payload(await client.call_tool(name, args))

            started = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
                availability={"income": "P1M"},
            )
            assert started["availability"] == {"income": "P1M"}
            exp = started["experiment_id"]

            assert not (await call("check_leakage", experiment_id=exp))["ok"]
            blocked = await call("fit", experiment_id=exp, n_trials=1, n_splits=2, gap="60D")
            assert blocked["error"]["code"] == "LEAKAGE_DETECTED"
            assert blocked["error"]["details"]["columns_to_drop"] == ["income"]

            fitted = await _fit_result(
                client,
                {
                    "experiment_id": exp,
                    "n_trials": 1,
                    "n_splits": 2,
                    "gap": "31D",
                    "drop_columns": ["income"],
                },
            )
            assert fitted["ok"] and "income" not in fitted["features"]

    anyio.run(run)
