"""Optional bearer-token authentication for the MCP HTTP transport (issue #76)."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("mcp")

from starlette.testclient import TestClient  # noqa: E402

from autoxgb.api.auth import TokenStore, hash_token  # noqa: E402
from autoxgb.mcp_server import create_server, http_app  # noqa: E402
from autoxgb.workspace import Workspace  # noqa: E402

READ, TRAIN = "mcp-read-token", "mcp-train-token"
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _rpc(method: str, params: dict | None = None, id_: int | None = 1) -> dict:
    msg: dict = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if id_ is not None:
        msg["id"] = id_
    return msg


def _result(response) -> dict:
    """The JSON-RPC message from a JSON or single-event SSE response."""
    text = response.text
    if response.headers.get("content-type", "").startswith("text/event-stream"):
        text = next(line[5:] for line in text.splitlines() if line.startswith("data:"))
    return json.loads(text)


@pytest.fixture
def server(tmp_path):
    mcp = create_server(Workspace(tmp_path / "ws"))
    yield mcp
    mcp._autoxgb_jobs.runner.close()


def _client(app) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1:8765")


def _initialize(client, token: str) -> dict:
    init = _rpc(
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    )
    r = client.post("/mcp", json=init, headers={**HEADERS, "Authorization": f"Bearer {token}"})
    assert r.status_code == 200, r.text
    session = (
        {"mcp-session-id": r.headers["mcp-session-id"]} if "mcp-session-id" in r.headers else {}
    )
    h = {**HEADERS, **session, "Authorization": f"Bearer {token}"}
    client.post("/mcp", json=_rpc("notifications/initialized", id_=None), headers=h)
    return h


def test_auth_off_is_unchanged(server):
    with _client(http_app(server)) as client:
        _initialize(client, "ignored")


def test_auth_on(server):
    store = TokenStore.from_env_value(
        f"reader:{hash_token(READ)}:read;trainer:{hash_token(TRAIN)}:train"
    )
    with _client(http_app(server, tokens=store)) as client:
        # Missing or invalid token.
        assert client.post("/mcp", json=_rpc("ping"), headers=HEADERS).status_code == 401
        bad = {**HEADERS, "Authorization": "Bearer nope"}
        r = client.post("/mcp", json=_rpc("ping"), headers=bad)
        assert r.status_code == 401
        assert r.headers["www-authenticate"].startswith("Bearer")
        assert client.get("/mcp", headers=bad).status_code == 401

        reader = _initialize(client, READ)
        # Read-only tool: allowed.
        r = client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": "list_models", "arguments": {}}),
            headers=reader,
        )
        assert r.status_code == 200, r.text
        assert "error" not in _result(r)
        for name, arguments in (
            ("list_governed_experiments", {}),
            ("experiment_report", {"experiment_id": "missing"}),
        ):
            r = client.post(
                "/mcp",
                json=_rpc("tools/call", {"name": name, "arguments": arguments}),
                headers=reader,
            )
            assert r.status_code == 200, (name, r.text)

        # Tool that writes: the read scope is not enough.
        call = _rpc("tools/call", {"name": "cancel_job", "arguments": {"job_id": "nope"}})
        r = client.post("/mcp", json=call, headers=reader)
        assert r.status_code == 403
        assert 'scope="train"' in r.headers["www-authenticate"]
        for name, arguments in (
            (
                "start_experiment",
                {"path": "missing.csv", "target": "default"},
            ),
            ("check_leakage", {"experiment_id": "missing"}),
            ("fit", {"experiment_id": "missing"}),
            (
                "unseal_holdout",
                {"experiment_id": "missing", "model_id": "missing", "reason": "test"},
            ),
            ("model_card", {"experiment_id": "missing", "model_id": "missing"}),
        ):
            r = client.post(
                "/mcp",
                json=_rpc("tools/call", {"name": name, "arguments": arguments}),
                headers=reader,
            )
            assert r.status_code == 403, (name, r.text)
        # Scoring/explanation tools declare readOnlyHint=False for governed audit
        # logging but remain in the read scope (matching REST /predict).
        for name in ("predict", "explain_model", "adverse_action_reasons"):
            scoring_call = _rpc("tools/call", {"name": name, "arguments": {"model_id": "nope"}})
            r = client.post("/mcp", json=scoring_call, headers=reader)
            assert r.status_code == 200, (name, r.text)
        # Batched calls are checked one by one.
        r = client.post(
            "/mcp",
            json=[_rpc("tools/call", {"name": "list_models", "arguments": {}}), call],
            headers=reader,
        )
        assert r.status_code == 403
        # Unknown tools need train.
        r = client.post("/mcp", json=_rpc("tools/call", {"name": "no_such_tool"}), headers=reader)
        assert r.status_code == 403

        trainer = _initialize(client, TRAIN)
        r = client.post("/mcp", json=call, headers=trainer)
        assert r.status_code == 200, r.text  # passes the guard; the tool reports the bad id
        r = client.post(
            "/mcp",
            json=_rpc(
                "tools/call",
                {
                    "name": "start_experiment",
                    "arguments": {"path": "missing.csv", "target": "default"},
                },
            ),
            headers=trainer,
        )
        assert r.status_code == 200, r.text


def test_host_check_kept_with_auth(server):
    store = TokenStore.from_env_value(f"reader:{hash_token(READ)}:read")
    with TestClient(http_app(server, tokens=store), base_url="http://evil.example") as client:
        r = client.post(
            "/mcp",
            json=_rpc("ping"),
            headers={**HEADERS, "Authorization": f"Bearer {READ}"},
        )
        assert r.status_code in (403, 421)
