"""In-memory tests for the governed MCP server (autoxgb.governance.mcp)."""

from __future__ import annotations

import json
import multiprocessing as mp
from functools import partial
from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
import threading

import anyio
import pytest

pytest.importorskip("mcp")

from autoxgb._jobs import Worker, _Stopped  # noqa: E402
from autoxgb.governance import GovernedExperiment  # noqa: E402
from autoxgb.governance.experiment import reserve_governed_fit_number  # noqa: E402
from autoxgb.governance.ledger import ExperimentLedger  # noqa: E402
from autoxgb.governance.mcp import MCP_V2, create_governed_server  # noqa: E402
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
        if MCP_V2:
            from mcp.client.client import Client

            async with Client(server) as client:
                yield client
        else:
            from mcp.shared.memory import create_connected_server_and_client_session

            async with create_connected_server_and_client_session(server._mcp_server) as session:
                yield session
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
        "model_sha256": "f" * 64,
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
    fields = {
        "fit": 1,
        "model_id": "model-crash-window",
        "model_sha256": "a" * 64,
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
