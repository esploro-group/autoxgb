"""End-to-end tests for the AutoXGBoost MCP server (in-memory and real stdio)."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mcp")

from autoxgb._jobs import JobRunner  # noqa: E402
from autoxgb.governance.ledger import ExperimentLedger  # noqa: E402
from autoxgb.mcp_server import Job, create_server, register_job_tools  # noqa: E402
from autoxgb.workspace import Workspace  # noqa: E402

EXPECTED_TOOLS = {
    "profile_dataset",
    "list_domain_templates",
    "train_model",
    "get_job",
    "cancel_job",
    "list_jobs",
    "list_models",
    "get_model",
    "inventory",
    "predict",
    "explain_model",
    "check_stability",
    "compare_models",
    "generate_model_card",
    "start_experiment",
    "list_governed_experiments",
    "check_leakage",
    "fit",
    "experiment_report",
    "unseal_holdout",
    "model_card",
}


@pytest.fixture
def credit_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    n = 360
    dates = pd.date_range("2019-01-01", periods=n, freq="D")
    util = rng.uniform(0, 1, n)
    income = rng.lognormal(10.5, 0.4, n)
    late = rng.poisson(0.6, n)
    logit = -2 + 3 * util + 0.8 * late - 0.00002 * income
    default = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(
        {
            "application_date": dates.strftime("%Y-%m-%d"),
            "utilization_rate": util.round(3),
            "income": income.round(0),
            "late_payments": late,
            "region": rng.choice(["north", "south", "west"], n),
            "default": default,
        }
    )
    p = tmp_path / "credit.csv"
    df.to_csv(p, index=False)
    return p


@asynccontextmanager
async def in_memory_client(server):
    # Match the real server lifespan. Join reapers before the next client
    # configures its logger, even if this session failed an assertion.
    try:
        from mcp.client.client import Client

        async with Client(server) as client:
            yield client
    finally:
        server._autoxgb_jobs.runner.close()


def _err(result) -> bool:
    # mcp 2.x uses snake_case attributes, 1.x camelCase
    return bool(getattr(result, "is_error", None) or getattr(result, "isError", None))


def _payload(result):
    assert not _err(result), result.content
    sc = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if sc:
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


async def _fit_result(client, args):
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


def test_full_tool_flow(tmp_path, credit_csv):
    server = create_server(Workspace(tmp_path / "ws"))

    async def run():
        async with in_memory_client(server) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            assert EXPECTED_TOOLS <= tools

            prof = _payload(
                await c.call_tool("profile_dataset", {"path": str(credit_csv), "target": "default"})
            )
            assert prof["n_rows"] == 360
            assert prof["target"]["suggested_task"] == "classification"
            assert "application_date" in prof["likely_time_columns"]

            started = _payload(
                await c.call_tool(
                    "train_model",
                    {
                        "path": str(credit_csv),
                        "target": "default",
                        "time_column": "application_date",
                        "n_trials": 2,
                        "n_splits": 3,
                        "metric": "roc_auc",
                        "wait_seconds": 120,
                    },
                )
            )
            job = started
            for _ in range(600):
                if job["status"] in ("completed", "failed"):
                    break
                await anyio.sleep(0.2)
                job = _payload(await c.call_tool("get_job", {"job_id": started["job_id"]}))
            assert job["status"] == "completed", job.get("error")
            model_id = job["result"]["model_id"]
            assert job["result"]["validation"]["strategy"] == "walk_forward"
            assert job["result"]["walk_forward"]["n_splits"] == 3
            assert job["progress"]["trial"] == 2

            models = _payload(await c.call_tool("list_models", {}))
            models = models if isinstance(models, list) else models["result"]
            assert models[0]["model_id"] == model_id
            saved = _payload(await c.call_tool("get_model", {"model_id": model_id}))
            manifest = job["result"]["manifest"]
            assert models[0]["manifest"] == saved["manifest"] == manifest
            record = _payload(await c.call_tool("inventory", {"model_id": model_id}))
            assert record == Workspace(tmp_path / "ws").inventory(model_id)

            pred = _payload(
                await c.call_tool(
                    "predict",
                    {
                        "model_id": model_id,
                        "records": [
                            {
                                "application_date": "2020-01-01",
                                "utilization_rate": 0.9,
                                "income": 30000,
                                "late_payments": 3,
                                "region": "north",
                            }
                        ],
                        "id_columns": ["application_date"],
                    },
                )
            )
            assert pred["n_rows"] == 1 and len(pred["probabilities"][0]) == 2
            [keyed] = pred["records"]
            assert keyed["application_date"] == "2020-01-01"
            assert keyed["prediction"] == pred["predictions"][0]

            current = tmp_path / "current.csv"
            pd.read_csv(credit_csv).drop(columns="default").to_csv(current, index=False)
            stability = _payload(
                await c.call_tool("check_stability", {"model_id": model_id, "path": str(current)})
            )
            assert stability["development_rows"] == manifest["n_rows"]
            assert stability["current_rows"] == 360
            assert set(stability["features"]) == {"income", "late_payments", "utilization_rate"}
            assert list(stability["scores"]) == ["raw P(1)"]
            assert stability["thresholds"] == [0.1, 0.25]
            assert stability["source"] in stability["markdown"]

            exp = _payload(await c.call_tool("explain_model", {"model_id": model_id, "top_k": 3}))
            assert len(exp["top_features"]) == 3

            exp_row = _payload(
                await c.call_tool(
                    "explain_model",
                    {"model_id": model_id, "path": str(credit_csv), "row_index": 5, "top_k": 3},
                )
            )
            assert len(exp_row["row"]["contributions"]) == 3

            card = _payload(await c.call_tool("generate_model_card", {"model_id": model_id}))
            assert "walk-forward" in card["markdown"].lower()
            assert "Score PSI uses raw P(1)" in card["markdown"]
            assert "## Reproducibility" in card["markdown"]
            assert manifest["data_sha256"] in card["markdown"]
            assert Path(card["path"]).exists()

            bad = await c.call_tool("get_model", {"model_id": "../etc"})
            assert _err(bad)

    anyio.run(run)


def test_governed_tools_registered_on_main_server(tmp_path):
    server = create_server(Workspace(tmp_path / "ws"))

    async def run():
        async with in_memory_client(server) as client:
            listed = (await client.list_tools()).tools
            tools = {tool.name for tool in listed}
            assert len(tools) == len(listed)
            assert EXPECTED_TOOLS <= tools

    anyio.run(run)


def test_list_jobs_reconciles_terminal_race_before_exposing_model(tmp_path, caplog):
    path = tmp_path / "jobs.db"
    runner = JobRunner(path, logging.getLogger(__name__))
    job_id = "governed-terminal-race"
    model_id = "model-not-yet-finalized"
    params = {"_governed_fit": {"experiment_id": "exp", "fit": 1}}
    internal = {
        "_governed_fit": {"fit": 1, "model_id": model_id},
        "_public_result": {"ok": True, "model_id": model_id},
        "model_id": model_id,
    }
    with sqlite3.connect(path) as db, db:
        db.execute(
            """INSERT INTO training_jobs(job_id,params,status,created_at)
               VALUES (?,?,'running','now')""",
            (job_id, json.dumps(params)),
        )

    ledger = ExperimentLedger(tmp_path / "ledger.jsonl")
    allow_finalize = False

    def finalize(row):
        if row["job_id"] != job_id:
            return
        if row["result"] and row["result"].get("_governed_finalized"):
            return
        if not allow_finalize:
            raise RuntimeError("ledger writer unavailable")
        entry = ledger.append_terminal_once("fit", job_id=job_id, fit=1, model_id=model_id)
        public = {"ok": True, "model_id": entry["model_id"]}
        with sqlite3.connect(path) as db, db:
            db.execute(
                "UPDATE training_jobs SET result=? WHERE job_id=?",
                (json.dumps({"_governed_finalized": True, "public": public}), job_id),
            )

    runner.add_terminal_callback(finalize)
    runner.recover = lambda: None
    reconcile = runner._reconcile_terminal_jobs
    transition_pending = True

    def complete_after_reconciliation():
        nonlocal transition_pending
        attempted = reconcile()
        if transition_pending:
            with sqlite3.connect(path) as db, db:
                db.execute(
                    """UPDATE training_jobs SET status='completed',result=?,finished_at='now'
                       WHERE job_id=?""",
                    (json.dumps(internal), job_id),
                )
            transition_pending = False
        return attempted

    runner._reconcile_terminal_jobs = complete_after_reconciliation

    class ToolRegistry:
        def __init__(self):
            self.tools = {}

        def tool(self, **kwargs):
            def register(func):
                self.tools[func.__name__] = func
                return func

            return register

    registry = ToolRegistry()
    jobs = SimpleNamespace(
        runner=runner,
        get=lambda key: Job(**runner.records(key)[0]),
    )
    register_job_tools(registry, jobs)

    try:
        with caplog.at_level(logging.ERROR):
            listed = registry.tools["list_jobs"]()
        assert listed[0]["status"] == "completed"
        assert listed[0]["model_id"] is None
        assert ledger.entries("fit") == []
        assert runner.records(None)[0]["result"] is None
        assert registry.tools["get_job"](job_id)["result"] is None
        assert "Terminal callback failed" in caplog.text

        allow_finalize = True
        listed = registry.tools["list_jobs"]()
        assert listed[0]["model_id"] == model_id
        (entry,) = ledger.entries("fit")
        assert entry["job_id"] == job_id
        assert ledger.verify() == []
    finally:
        runner.close()


def test_finalized_governed_callback_is_skipped_across_restart(tmp_path):
    path = tmp_path / "jobs.db"
    job_id = "persisted-governed-finalization"
    governed_calls = []
    ordinary_calls = []

    def governed_callback(row):
        governed_calls.append(row["job_id"])

    def ordinary_callback(row):
        ordinary_calls.append(row["job_id"])

    runner = JobRunner(path, logging.getLogger(__name__))
    try:
        runner.add_terminal_callback(governed_callback, skip_finalized_governed=True)
        runner.add_terminal_callback(ordinary_callback)
        with sqlite3.connect(path) as db:
            db.execute(
                """INSERT INTO training_jobs(job_id,params,status,created_at,result)
                   VALUES (?,?,'completed','now',?)""",
                (
                    job_id,
                    json.dumps({"_governed_fit": {"experiment_id": "exp"}}),
                    json.dumps(
                        {
                            "_governed_finalized": True,
                            "public": {
                                "ok": False,
                                "error": {"code": "FIT_FINALIZATION_FAILED"},
                            },
                        }
                    ),
                ),
            )
        assert runner.records(job_id)[0]["result"]["_governed_finalized"] is True
        runner.records()
        assert governed_calls == []
        assert ordinary_calls == [job_id, job_id]
    finally:
        runner.close()

    restarted = JobRunner(path, logging.getLogger(__name__))
    try:
        restarted.add_terminal_callback(governed_callback, skip_finalized_governed=True)
        restarted.add_terminal_callback(ordinary_callback)
        restarted.records(job_id)
        restarted.records()
    finally:
        restarted.close()

    assert governed_calls == []
    assert ordinary_calls == [job_id] * 5


def test_governed_workflow_on_main_server(tmp_path, credit_csv):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    data = allowed / "credit.csv"
    frame = pd.read_csv(credit_csv)
    frame["default_copy"] = frame["default"].map({0: "no", 1: "yes"})
    frame.to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws", allowed_dirs=[allowed])
    server = create_server(ws)

    async def run():
        async with in_memory_client(server) as client:

            async def call(name, **args):
                return _payload(await client.call_tool(name, args))

            denied = await call(
                "start_experiment",
                path=str(credit_csv),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
            )
            assert denied["error"]["code"] == "DATA_NOT_FOUND"

            started = await call(
                "start_experiment",
                path=str(data),
                target="default",
                time_column="application_date",
                holdout_start="2019-12-01",
            )
            assert started["ok"] is True
            experiment_id = started["experiment_id"]
            checked = await call("check_leakage", experiment_id=experiment_id)
            assert "default_copy" in checked["columns_to_drop"]

            blocked = await call("fit", experiment_id=experiment_id, n_trials=1)
            assert blocked["error"]["code"] == "LEAKAGE_DETECTED"

            listed = await call("list_governed_experiments")
            (experiment,) = listed["experiments"]
            assert experiment["experiment_id"] == experiment_id
            assert experiment["holdout_state"] == "sealed"
            assert experiment["fits"] == 0
            assert experiment["fit_attempts"] == 1

            report = await call("experiment_report", experiment_id=experiment_id)
            assert report["counts"]["fits"] == 0
            assert report["counts"]["fit_attempts"] == 1
            assert report["holdout"]["state"] == "sealed"
            fit = await _fit_result(
                client,
                {
                    "experiment_id": experiment_id,
                    "n_trials": 1,
                    "n_splits": 2,
                    "drop_columns": blocked["error"]["details"]["columns_to_drop"],
                },
            )
            assert fit["ok"] is True
            assert fit["experiment_id"] == experiment_id

    anyio.run(run)


def test_profile_time_columns(tmp_path):
    # Late invalid entries exercise the whole column, not just the detection sample.
    days = [f"2024-01-{day:02}" for day in range(21, 0, -1)]
    dated = tmp_path / "dated.csv"
    pd.DataFrame({"event_date": [*days, "invalid", None], "event_year": [2024] * 23}).to_csv(
        dated, index=False
    )
    undated = tmp_path / "undated.csv"
    pd.DataFrame({"counter": [1, 2], "label": ["a", "b"]}).to_csv(undated, index=False)

    async def run():
        async with in_memory_client(create_server(Workspace(tmp_path / "ws"))) as client:

            async def profile(path):
                return _payload(await client.call_tool("profile_dataset", {"path": str(path)}))

            dated_profile = await profile(dated)
            assert dated_profile["likely_time_columns"] == ["event_date", "event_year"]
            year_start = "2024-01-01T00:00:00"
            assert dated_profile["time_column_stats"] == {
                "event_date": {
                    "min": year_start,
                    "max": "2024-01-21T00:00:00",
                    "p75": "2024-01-16T00:00:00",
                    "p80": "2024-01-17T00:00:00",
                    "unparseable_count": 2,
                },
                "event_year": {
                    "min": year_start,
                    "max": year_start,
                    "p75": year_start,
                    "p80": year_start,
                    "unparseable_count": 0,
                },
            }
            plain = await profile(undated)
            assert plain["likely_time_columns"] == []
            assert plain["time_column_stats"] == {}

    anyio.run(run)


def test_profile_integer_dates_and_mixed_offsets(tmp_path):
    csv = tmp_path / "timestamps.csv"
    pd.DataFrame(
        {
            "compact_date": [20240101, 20240230],
            "invalid_date": [20240230, 20240231],
            "unix_time": [1704067200, 1704153600],
            "zoned_time": ["2024-01-01T10:00:00+02:00", "2024-01-01T04:00:00-05:00"],
        }
    ).to_csv(csv, index=False)
    stats = Workspace(tmp_path / "ws").profile_dataset(csv)["time_column_stats"]
    assert stats["compact_date"]["min"] == "2024-01-01T00:00:00"
    assert stats["compact_date"]["unparseable_count"] == 1
    assert stats["invalid_date"] == dict.fromkeys(["min", "max", "p75", "p80"]) | {
        "unparseable_count": 2
    }
    assert stats["unix_time"]["p80"] == "2024-01-01T19:12:00"
    assert stats["zoned_time"]["min"] == "2024-01-01T08:00:00+00:00"
    assert stats["zoned_time"]["max"] == "2024-01-01T09:00:00+00:00"


def test_profile_rejects_time_without_explicit_year(tmp_path):
    csv = tmp_path / "relative.csv"
    pd.DataFrame(
        {
            "event_time": ["08:15", "12:30"],
            "relative_date": ["today", "now"],
            "offset_time": ["08:15 UTC+0200", "12:30:00.2024"],
            "partial_date": ["08:15 2024", "12:30 Jan 2024"],
        }
    ).to_csv(csv, index=False)
    profile = Workspace(tmp_path / "ws").profile_dataset(csv)
    assert set(profile["likely_time_columns"]) == {
        "event_time",
        "relative_date",
        "offset_time",
        "partial_date",
    }
    for name in profile["likely_time_columns"]:
        assert profile["time_column_stats"][name] == {
            "min": None,
            "max": None,
            "p75": None,
            "p80": None,
            "unparseable_count": 2,
        }


def test_profile_accepts_dates_after_clock_time(tmp_path):
    csv = tmp_path / "clock_first.csv"
    pd.DataFrame(
        {"event_time": ["08:15 2024-01-01", "09:30 Jan-2024-13", "12:30:45 31 Dec 2024"]}
    ).to_csv(csv, index=False)
    profile = Workspace(tmp_path / "ws").profile_dataset(csv)
    assert profile["likely_time_columns"] == ["event_time"]
    stats = profile["time_column_stats"]["event_time"]
    assert stats["min"] == "2024-01-01T08:15:00"
    assert stats["max"] == "2024-12-31T12:30:45"
    assert stats["unparseable_count"] == 0


def test_profile_interpolates_across_wide_date_range(tmp_path):
    csv = tmp_path / "wide.csv"
    pd.DataFrame({"event_date": ["2200-01-01", "1700-01-01"]}).to_csv(csv, index=False)
    stats = Workspace(tmp_path / "ws").profile_dataset(csv)["time_column_stats"]["event_date"]
    assert stats == {
        "min": "1700-01-01T00:00:00",
        "max": "2200-01-01T00:00:00",
        "p75": "2074-12-31T18:00:00",
        "p80": "2099-12-31T19:12:00",
        "unparseable_count": 0,
    }


def test_bad_path_is_tool_error(tmp_path):
    server = create_server(Workspace(tmp_path / "ws"))

    async def run():
        async with in_memory_client(server) as c:
            res = await c.call_tool("profile_dataset", {"path": str(tmp_path / "nope.csv")})
            assert _err(res)

    anyio.run(run)


def test_allowed_dirs(tmp_path, credit_csv):
    other = tmp_path / "elsewhere"
    other.mkdir()
    ws = Workspace(tmp_path / "ws", allowed_dirs=[other])
    with pytest.raises(ValueError, match="outside AUTOXGB_ALLOWED_DIRS"):
        ws.resolve_data_path(credit_csv)


@pytest.mark.slow
def test_stdio_transport(tmp_path, credit_csv):
    """Spawn `autoxgb mcp` as a real subprocess and talk JSON-RPC over stdio."""
    from mcp import StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "autoxgb.mcp_server", "--home", str(tmp_path / "ws")],
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )

    async def check_server(c):
        tools = {t.name for t in (await c.list_tools()).tools}
        prof = _payload(await c.call_tool("profile_dataset", {"path": str(credit_csv)}))
        assert EXPECTED_TOOLS <= tools
        assert prof["n_columns"] == 6
        # No follow-up request should be necessary to unblock a spawned
        # worker while the MCP server is waiting on its input pipe.
        result = _payload(
            await c.call_tool(
                "train_model",
                {
                    "path": str(credit_csv),
                    "target": "default",
                    "n_trials": 1,
                    "n_jobs": 1,
                    "n_splits": 2,
                    "wait_seconds": 300,
                },
            )
        )
        assert result["status"] == "completed", result

    async def run():
        from mcp.client.client import Client

        async with Client(params) as c:
            await check_server(c)

    anyio.run(run)


@pytest.mark.parametrize("gap,last_train", [(2, 45), ("1D", 46)])
def test_period_split_through_mcp(tmp_path, credit_csv, gap, last_train):
    df = pd.read_csv(credit_csv)
    df["application_date"] = np.repeat(pd.bdate_range("2026-01-05", periods=60), 6)
    df.to_csv(credit_csv, index=False)
    server = create_server(Workspace(tmp_path / "ws"))

    async def run():
        async with in_memory_client(server) as client:
            params = {
                "path": str(credit_csv),
                "target": "default",
                "time_column": "application_date",
                "split_by": "period",
                "gap": gap,
                "n_splits": 3,
                "n_trials": 1,
                "wait_seconds": 120,
            }
            job = _payload(await client.call_tool("train_model", params))
            assert job["status"] == "completed", job.get("error")
            saved = job["result"]
            info = saved["validation"]
            assert info["n_periods"] == 60
            assert info["gap"] == gap
            dates = df["application_date"].drop_duplicates().tolist()
            assert pd.Timestamp(info["train_period"][1]) == dates[last_train]
            assert pd.Timestamp(info["holdout_period"][0]) == dates[48]
            card = _payload(
                await client.call_tool("generate_model_card", {"model_id": saved["model_id"]})
            )
            assert "split by period: 60 dates" in card["markdown"]
            assert info["folds"][0]["test_start"] in card["markdown"]
            assert info["holdout_period"][0] in card["markdown"]

    anyio.run(run)


def test_purged_kfold_through_mcp(tmp_path, credit_csv):
    server = create_server(Workspace(tmp_path / "ws"))

    async def run():
        async with in_memory_client(server) as client:
            params = {
                "path": str(credit_csv),
                "target": "default",
                "time_column": "application_date",
                "cv": "purged_kfold",
                "label_horizon": 2,
                "embargo": 1,
                "n_trials": 1,
                "wait_seconds": 120,
            }
            job = _payload(await client.call_tool("train_model", params))
            assert job["status"] == "completed", job.get("error")
            model = {"model_id": job["result"]["model_id"]}
            saved = _payload(await client.call_tool("get_model", model))
            info = saved["validation"]
            assert info["strategy"] == "purged_kfold"
            assert (info["label_horizon"], info["embargo"]) == (2, 1)
            card = _payload(await client.call_tool("generate_model_card", model))
            assert "### Purged k-fold" in card["markdown"]
            assert "### Walk-forward" not in card["markdown"]
            assert _err(await client.call_tool("train_model", {**params, "embargo": -1}))

    anyio.run(run)


def test_entity_exclusions_through_mcp(tmp_path, credit_csv):
    df = pd.read_csv(credit_csv)
    df["day"] = np.arange(len(df))
    df["account"] = np.where(df.day % 4, df.day, -1)
    df.to_csv(credit_csv, index=False)
    workspace = Workspace(tmp_path / "ws")
    server = create_server(workspace)

    async def run():
        async with in_memory_client(server) as client:
            params = {
                "path": str(credit_csv),
                "target": "default",
                "time_column": "day",
                "entity_column": "account",
                "n_trials": 1,
                "wait_seconds": 120,
            }
            job = _payload(await client.call_tool("train_model", params))
            assert job["status"] == "completed", job.get("error")
            saved = job["result"]
            assert "account" not in workspace.get_model(saved["model_id"])["input_columns"]
            assert saved["validation"]["holdout_exclusions"]["excluded_rows"] == 72

    anyio.run(run)


def test_tool_and_job_logs_exclude_arguments(tmp_path, credit_csv, monkeypatch, capsys):
    monkeypatch.setenv("AUTOXGB_LOG_FORMAT", "json")
    ws = Workspace(str(tmp_path / "ws"))

    # Exercise a real error in a spawned worker. Neither the input nor the
    # exception mentioning the missing target should appear in the logs.
    credit_csv.write_text("feature,private-row\n1,0\n2,1\n", encoding="utf-8")
    server = create_server(ws)

    async def run():
        async with in_memory_client(server) as client:
            return _payload(
                await client.call_tool(
                    "train_model",
                    {"path": str(credit_csv), "target": "private-target", "wait_seconds": 120},
                )
            )

    result = anyio.run(run)
    assert result["status"] == "failed"
    assert "private-target" in result["error"]
    logs = capsys.readouterr().err
    assert "private-" not in logs and str(credit_csv) not in logs
    events = [json.loads(line) for line in logs.splitlines() if line.startswith("{")]
    assert [e["message"] for e in events] == [
        "Tool train_model",
        "Training queued",
        "Training running",
        "Training failed",
    ]
    assert all(e["job_id"] == result["job_id"] for e in events[1:])
    assert events[0]["request_id"] and len({e["request_id"] for e in events}) == 1


def test_tuning_controls_through_mcp(tmp_path, credit_csv):
    workspace = Workspace(tmp_path / "ws")
    server = create_server(workspace)

    async def run():
        async with in_memory_client(server) as client:
            params = {
                "path": str(credit_csv),
                "target": "default",
                "time_column": "application_date",
                "n_splits": 3,
                "n_trials": 1,
                "pruning": True,
                "n_jobs": 1,
                "device": "cpu",
                "optuna_jobs": 2,
                "early_stopping_rounds": 4,
                "wait_seconds": 120,
            }
            job = _payload(await client.call_tool("train_model", params))
            assert job["status"] == "completed", job.get("error")
            saved = workspace.get_model(job["result"]["model_id"])
            assert saved["best_params"]["n_jobs"] == 1
            assert saved["best_params"]["device"] == "cpu"
            assert saved["validation"]["pruned_trials"] == 0
            assert (
                "n_estimators chosen by early stopping"
                in workspace.model_card(saved["model_id"])["markdown"]
            )
            assert "**Pruned trials:** 0" in workspace.model_card(saved["model_id"])["markdown"]

    anyio.run(run)


def test_monotone_constraints_on_model_card(tmp_path, credit_csv):
    ws = Workspace(tmp_path / "ws")
    server = create_server(ws)
    directions = {"income": -1, "utilization_rate": 1}

    async def run():
        async with in_memory_client(server) as client:
            params = {
                "path": str(credit_csv),
                "target": "default",
                "n_trials": 1,
                "wait_seconds": 120,
                "monotone_constraints": directions,
            }
            invalid = {**params, "monotone_constraints": {"income": True}}
            assert _err(await client.call_tool("train_model", invalid))
            job = _payload(await client.call_tool("train_model", params))
            assert job["status"] == "completed", job.get("error")
            model_id = job["result"]["model_id"]
            assert ws.get_model(model_id)["monotone_constraints"] == directions
            assert ws.load_trainer(model_id).monotone_constraints == directions
            card = ws.model_card(model_id)["markdown"]
            features = card.split("## Features", 1)[1].split("\n## ", 1)[0]
            assert "`income` (non-increasing)" in features
            assert "`utilization_rate` (non-decreasing)" in features

    anyio.run(run)


def test_evaluation_only_mcp_card(tmp_path, credit_csv):
    async def run():
        async with in_memory_client(create_server(Workspace(tmp_path / "ws"))) as c:
            job = _payload(
                await c.call_tool(
                    "train_model",
                    {
                        "path": str(credit_csv),
                        "target": "default",
                        "time_column": "application_date",
                        "evaluation_only_columns": ["region"],
                        "min_group_size": 8,
                        "n_trials": 1,
                        "wait_seconds": 120,
                    },
                )
            )
            assert job["status"] == "completed"
            saved = _payload(
                await c.call_tool("get_model", {"model_id": job["result"]["model_id"]})
            )
            assert "region" not in saved["input_columns"]
            card = _payload(
                await c.call_tool("generate_model_card", {"model_id": job["result"]["model_id"]})
            )
            assert "Holdout group metrics" in card["markdown"]
            assert "fewer than 8" in card["markdown"]
            assert "**region**" in card["markdown"]

    anyio.run(run)


def test_compare_models_matches_workspace(tmp_path, credit_csv):
    ws = Workspace(tmp_path / "ws", allowed_dirs=[tmp_path])
    model = ws.train(
        credit_csv, "default", n_trials=1, n_jobs=1, time_column="application_date", n_splits=2
    )["model_id"]
    later = pd.read_csv(credit_csv).tail(70)
    path = tmp_path / "later.csv"
    later.to_csv(path, index=False)
    expected = ws.compare(model, model, path, target="default")
    assert expected["rows"] == 70
    assert expected["difference"]["auc"] == 0
    server = create_server(ws)

    async def run():
        async with in_memory_client(server) as client:
            args = {"champion": model, "challenger": model, "path": str(path), "target": "default"}
            assert _payload(await client.call_tool("compare_models", args)) == expected
            assert _err(await client.call_tool("compare_models", dict(args, path=str(credit_csv))))

    anyio.run(run)


def test_governed_model_keeps_its_seal_in_the_main_server(tmp_path, credit_csv):
    from autoxgb.governance import GovernedExperiment

    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        credit_csv,
        "default",
        time_column="application_date",
        holdout_start="2019-11-01",
        holdout_end="2019-11-30",
        workspace=ws,
    )
    model = exp.fit(n_trials=1, n_splits=2, n_jobs=1)["model_id"]
    frame = pd.read_csv(credit_csv)
    tail = tmp_path / "tail.csv"
    frame[frame.application_date >= "2019-11-01"].to_csv(tail, index=False)
    later = tmp_path / "later.csv"
    frame[frame.application_date > "2019-11-30"].to_csv(later, index=False)
    benchmark = tmp_path / "benchmark.csv"
    frame[frame.application_date.between("2019-11-01", "2019-11-30")].to_csv(benchmark, index=False)
    server = create_server(ws)

    async def run():
        async with in_memory_client(server) as client:
            args = {"champion": model, "challenger": model, "target": "default"}
            refused = _payload(await client.call_tool("compare_models", args | {"path": str(tail)}))
            assert refused["ok"] is False
            assert refused["error"]["code"] == "HOLDOUT_SEALED"
            assert refused["error"]["details"]["rows_in_window"] == 30
            outside = _payload(
                await client.call_tool("compare_models", args | {"path": str(later)})
            )
            assert outside["rows"] == 26
            refused_benchmark = _payload(
                await client.call_tool(
                    "compare_models", args | {"path": str(later), "benchmark_train": str(benchmark)}
                )
            )
            assert refused_benchmark["ok"] is False
            assert refused_benchmark["error"]["code"] == "HOLDOUT_SEALED"
            assert refused_benchmark["error"]["details"]["rows_in_window"] == 30
            assert not exp.ledger.entries("holdout_evaluated")

            predicted = _payload(
                await client.call_tool("predict", {"model_id": model, "path": str(credit_csv)})
            )
            assert predicted["n_rows"] == 360
            [scored] = exp.ledger.entries("holdout_scored")
            assert (scored["source"], scored["rows"], scored["sealed"]) == ("predict", 30, True)

            exp.unseal(model, "only candidate")
            allowed = _payload(await client.call_tool("compare_models", args | {"path": str(tail)}))
            assert allowed["rows"] == 56
            [evaluated] = exp.ledger.entries("holdout_evaluated")
            assert (evaluated["source"], evaluated["rows"]) == ("compare_models", 30)
            assert exp.ledger.verify() == []

    anyio.run(run)


def test_job_result_survives_server_restart(tmp_path, credit_csv):
    async def run():
        root = tmp_path / "ws"
        async with in_memory_client(create_server(Workspace(root))) as client:
            result = _payload(
                await client.call_tool(
                    "train_model",
                    {
                        "path": str(credit_csv),
                        "target": "default",
                        "n_trials": 1,
                        "n_splits": 2,
                        "n_jobs": 1,
                        "wait_seconds": 120,
                    },
                )
            )
            assert result["status"] == "completed", result
        async with in_memory_client(create_server(Workspace(root))) as client:
            saved = _payload(await client.call_tool("get_job", {"job_id": result["job_id"]}))
            assert saved == result
            assert Workspace(root).get_model(saved["result"]["model_id"])["target"] == "default"

    anyio.run(run)


def test_cancel_active_and_queued_jobs(tmp_path, credit_csv, monkeypatch):
    monkeypatch.setenv("AUTOXGB_MCP_WORKERS", "1")
    ws = Workspace(tmp_path / "ws")
    server = create_server(ws)

    async def run():
        async with in_memory_client(server) as client:
            params = {
                "path": str(credit_csv),
                "target": "default",
                "n_trials": 3,
                "n_splits": 2,
                "n_jobs": 1,
            }
            first = _payload(await client.call_tool("train_model", params))
            second = _payload(await client.call_tool("train_model", params))
            assert second["status"] == "queued"
            queued = {"job_id": second["job_id"]}
            assert _payload(await client.call_tool("cancel_job", queued))["status"] == "cancelled"
            active = {"job_id": first["job_id"]}
            with anyio.fail_after(90):
                while True:
                    running = _payload(await client.call_tool("get_job", active))
                    assert running["status"] in {"queued", "running"}, running
                    if running["status"] == "running":
                        break
                    await anyio.sleep(0.1)
                pending = _payload(await client.call_tool("cancel_job", active))
                assert pending["status"] in {"cancelling", "cancelled"}
                while True:
                    current = _payload(await client.call_tool("get_job", active))
                    if current["status"] == "cancelled":
                        break
                    assert current["status"] == "cancelling", current
                    await anyio.sleep(0.1)
            assert _payload(await client.call_tool("cancel_job", active)) == current
            assert not list(ws.models_dir.iterdir())

    anyio.run(run)


def test_profile_rejects_a_header_only_file(tmp_path):
    from autoxgb.workspace import WorkspaceError

    csv = tmp_path / "empty.csv"
    csv.write_text("a,b\n")
    with pytest.raises(WorkspaceError, match="no rows or no columns"):
        Workspace(tmp_path / "ws").profile_dataset(csv)


def test_profile_classifies_high_cardinality_text_target(tmp_path):
    csv = tmp_path / "labels.csv"
    pd.DataFrame({"x": range(25), "label": [f"class_{i}" for i in range(25)]}).to_csv(
        csv, index=False
    )

    profile = Workspace(tmp_path / "ws").profile_dataset(csv, target="label")

    assert profile["target"]["name"] == "label"
    assert profile["target"]["suggested_task"] == "classification"
    assert len(profile["target"]["class_balance"]) == 25


def test_profile_treats_high_cardinality_numeric_target_as_regression(tmp_path):
    csv = tmp_path / "numbers.csv"
    values = list(range(25))
    pd.DataFrame({"x": range(25), "target": values}).to_csv(csv, index=False)

    profile = Workspace(tmp_path / "ws").profile_dataset(csv, target="target")

    assert profile["target"]["name"] == "target"
    assert profile["target"]["suggested_task"] == "regression"
    assert profile["target"]["mean"] == pytest.approx(12.0)
    assert profile["target"]["std"] == pytest.approx(pd.Series(values).std())


def test_tool_annotations_mark_scoring_tools_as_writes(tmp_path):
    server = create_server(Workspace(tmp_path / "ws"))

    async def run():
        async with in_memory_client(server) as client:
            by_name = {
                t.name: bool(
                    getattr(t.annotations, "read_only_hint", None)
                    or getattr(t.annotations, "readOnlyHint", False)
                )
                for t in (await client.list_tools()).tools
            }
            read_only = {
                "profile_dataset",
                "list_domain_templates",
                "get_job",
                "list_jobs",
                "list_models",
                "get_model",
                "inventory",
                "list_governed_experiments",
                "experiment_report",
            }
            writes = {
                "train_model",
                "cancel_job",
                "predict",
                "compare_models",
                "check_stability",
                "explain_model",
                "adverse_action_reasons",
                "generate_model_card",
                "start_experiment",
                "check_leakage",
                "fit",
                "unseal_holdout",
                "model_card",
            }
            assert set(by_name) == read_only | writes
            for name in read_only:
                assert by_name[name] is True, name
            for name in writes:
                assert by_name[name] is False, name

    anyio.run(run)
