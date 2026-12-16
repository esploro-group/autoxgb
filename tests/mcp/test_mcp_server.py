"""End-to-end tests for the AutoXGBoost MCP server (in-memory and real stdio)."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mcp")

from autoxgb.mcp_server import MCP_V2, create_server  # noqa: E402
from autoxgb.workspace import Workspace  # noqa: E402

EXPECTED_TOOLS = {
    "profile_dataset",
    "list_domain_templates",
    "train_model",
    "get_job",
    "list_jobs",
    "list_models",
    "get_model",
    "inventory",
    "predict",
    "explain_model",
    "check_stability",
    "compare_models",
    "generate_model_card",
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
    if MCP_V2:
        from mcp.client.client import Client

        async with Client(server) as client:
            yield client
    else:
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(server._mcp_server) as session:
            yield session


def _err(result) -> bool:
    # mcp 2.x uses snake_case attributes, 1.x camelCase
    return bool(getattr(result, "is_error", None) or getattr(result, "isError", None))


def _payload(result):
    assert not _err(result), result.content
    sc = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if sc:
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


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
                    },
                )
            )
            assert pred["n_rows"] == 1 and len(pred["probabilities"][0]) == 2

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


def test_stdio_transport(tmp_path, credit_csv):
    """Spawn `autoxgb mcp` as a real subprocess and talk JSON-RPC over stdio."""
    from mcp import StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "autoxgb.mcp_server", "--home", str(tmp_path / "ws")],
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )

    async def run():
        if MCP_V2:
            from mcp.client.client import Client

            async with Client(params) as c:
                tools = {t.name for t in (await c.list_tools()).tools}
                prof = _payload(await c.call_tool("profile_dataset", {"path": str(credit_csv)}))
        else:
            from mcp import ClientSession
            from mcp.client.stdio import stdio_client

            async with stdio_client(params) as (r, w), ClientSession(r, w) as c:
                await c.initialize()
                tools = {t.name for t in (await c.list_tools()).tools}
                prof = _payload(await c.call_tool("profile_dataset", {"path": str(credit_csv)}))
        assert EXPECTED_TOOLS <= tools
        assert prof["n_columns"] == 6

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

    def fail_training(**kwargs):
        raise ValueError("private-row")

    monkeypatch.setattr(ws, "train", fail_training)
    server = create_server(ws)

    async def run():
        async with in_memory_client(server) as client:
            return _payload(
                await client.call_tool(
                    "train_model",
                    {"path": str(credit_csv), "target": "private-target", "wait_seconds": 3},
                )
            )

    result = anyio.run(run)
    assert result["status"] == "failed"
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
