"""Optional bearer-token authentication for the Studio API (issue #76)."""

import io
import logging

import pytest
from fastapi.testclient import TestClient

from autoxgb.api.auth import (
    TokenConfigError,
    TokenStore,
    hash_token,
    load_token_store,
    studio_route_scope,
)
from autoxgb.api.server import create_app, get_app

READ, TRAIN, ADMIN = "read-token-xyz", "train-token-xyz", "admin-token-xyz"
CSV = b"x,target\n1,0\n2,1\n3,0\n4,1\n"


def _store() -> TokenStore:
    return TokenStore.from_env_value(
        f"reader:{hash_token(READ)}:read;"
        f"trainer:{hash_token(TRAIN)}:train;"
        f"boss:{hash_token(ADMIN)}:admin"
    )


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def open_client(tmp_path):
    return TestClient(create_app(data_dir=str(tmp_path / "data")))


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(data_dir=str(tmp_path / "data"), tokens=_store()))


def _upload(client, headers=None):
    return client.post(
        "/api/datasets",
        files={"file": ("d.csv", io.BytesIO(CSV), "text/csv")},
        headers=headers or {},
    )


# -- auth off (default) -----------------------------------------------------------


def test_auth_off_by_default(open_client):
    assert open_client.get("/api/models").status_code == 200
    assert _upload(open_client).status_code == 200
    assert open_client.delete("/api/models/1").status_code == 200


def test_auth_off_ignores_authorization_header(open_client):
    assert open_client.get("/api/models", headers=_bearer("anything")).status_code == 200


def test_get_app_without_token_env_has_no_auth(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOXGB_API_TOKENS_FILE", raising=False)
    monkeypatch.delenv("AUTOXGB_API_TOKENS", raising=False)
    monkeypatch.setenv("AUTOXGB_DATA_DIR", str(tmp_path / "data"))
    client = TestClient(get_app(), base_url="http://127.0.0.1")
    assert client.get("/api/models").status_code == 200


# -- auth on ----------------------------------------------------------------------


def test_health_is_public(client):
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize(
    "headers",
    [{}, _bearer("wrong"), {"Authorization": READ}, {"Authorization": f"Basic {READ}"}],
)
def test_missing_or_invalid_token_is_401(client, headers):
    r = client.get("/api/models", headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"].startswith("Bearer")
    assert READ not in r.text


@pytest.mark.parametrize("path", ["/", "/ready", "/docs", "/openapi.json", "/api/dashboard"])
def test_every_route_but_health_needs_a_token(client, path):
    assert client.get(path).status_code == 401


def test_read_token_reads(client):
    assert client.get("/api/models", headers=_bearer(READ)).status_code == 200
    assert client.get("/api/datasets", headers=_bearer(READ)).status_code == 200


def test_read_token_cannot_write(client):
    r = _upload(client, _bearer(READ))
    assert r.status_code == 403
    assert 'scope="train"' in r.headers["www-authenticate"]


def test_train_token_uploads(client):
    assert _upload(client, _bearer(TRAIN)).status_code == 200


@pytest.mark.parametrize(
    "method, path",
    [
        ("DELETE", "/api/models/1"),
        ("PATCH", "/api/models/1/active"),
        ("GET", "/api/models/1/download"),
        ("DELETE", "/api/datasets/1"),
        ("DELETE", "/api/experiments/1"),
    ],
)
def test_destructive_routes_need_admin(client, method, path):
    for token in (READ, TRAIN):
        r = client.request(method, path, headers=_bearer(token))
        assert r.status_code == 403, (token, r.text)
    # Admin passes the guard; the route then handles the missing record.
    assert client.request(method, path, headers=_bearer(ADMIN)).status_code not in (401, 403)


def test_admin_deletes_dataset(client):
    ds = _upload(client, _bearer(ADMIN)).json()
    assert client.delete(f"/api/datasets/{ds['id']}", headers=_bearer(TRAIN)).status_code == 403
    assert client.delete(f"/api/datasets/{ds['id']}", headers=_bearer(ADMIN)).status_code == 200


def test_cors_preflight_passes_and_401_has_cors_headers(client):
    origin = "http://localhost:3000"
    pre = client.options(
        "/api/models",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert pre.status_code == 200
    r = client.get("/api/models", headers={"Origin": origin})
    assert r.status_code == 401
    assert r.headers["access-control-allow-origin"] == origin


def test_origin_and_host_guards_still_apply_with_auth(tmp_path):
    app = create_app(data_dir=str(tmp_path / "data"), allowed_hosts=["127.0.0.1"], tokens=_store())
    client = TestClient(app, base_url="http://127.0.0.1")
    assert client.get("/api/models", headers=_bearer(ADMIN)).status_code == 200
    r = client.get("/api/models", headers={**_bearer(ADMIN), "Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.get("/api/models", headers={**_bearer(ADMIN), "Host": "attacker.example"})
    assert r.status_code == 403


def test_tokens_are_not_logged(client, caplog):
    with caplog.at_level(logging.DEBUG):
        client.get("/api/models", headers=_bearer(READ))
        client.get("/api/models", headers=_bearer("wrong-secret"))
    assert READ not in caplog.text
    assert hash_token(READ) not in caplog.text
    assert "wrong-secret" not in caplog.text


# -- configuration ----------------------------------------------------------------


def test_route_scopes():
    assert studio_route_scope("GET", "/health") is None
    assert studio_route_scope("GET", "/api/models") == "read"
    assert studio_route_scope("POST", "/api/models/3/predict") == "read"
    assert studio_route_scope("POST", "/api/experiments") == "train"
    assert studio_route_scope("GET", "/api/models/3/download") == "admin"
    assert studio_route_scope("PATCH", "/api/models/3/active") == "admin"
    assert studio_route_scope("DELETE", "/api/models/3") == "admin"


def test_tokens_file(tmp_path, monkeypatch):
    path = tmp_path / "tokens.toml"
    path.write_text(
        f'[[tokens]]\nname = "alice"\nsha256 = "{hash_token(READ)}"\nscopes = ["read"]\n'
    )
    monkeypatch.setenv("AUTOXGB_API_TOKENS_FILE", str(path))
    monkeypatch.delenv("AUTOXGB_API_TOKENS", raising=False)
    store = load_token_store()
    assert store is not None and len(store) == 1
    principal = store.authenticate(READ)
    assert principal is not None and principal.name == "alice"
    assert principal.scopes == {"read"}
    assert store.authenticate("nope") is None
    assert hash_token(READ) not in repr(store) + repr(principal)

    monkeypatch.setenv("AUTOXGB_DATA_DIR", str(tmp_path / "data"))
    app = TestClient(get_app(), base_url="http://127.0.0.1")
    assert app.get("/api/models").status_code == 401
    assert app.get("/api/models", headers=_bearer(READ)).status_code == 200


def test_scopes_nest():
    store = _store()
    assert store.authenticate(ADMIN).scopes == {"read", "train", "admin"}
    assert store.authenticate(TRAIN).scopes == {"read", "train"}


@pytest.mark.parametrize(
    "value",
    [
        "alice:nothex:read",
        f"alice:{hash_token('x')}:root",
        f"alice:{hash_token('x')}",
        f":{hash_token('x')}:read",
        f"alice:{hash_token('x')}:",
    ],
)
def test_bad_inline_tokens_are_refused(value):
    with pytest.raises(TokenConfigError):
        TokenStore.from_env_value(value)


def test_bad_tokens_file_is_refused(tmp_path):
    path = tmp_path / "tokens.toml"
    path.write_text('[[tokens]]\nname = "a"\nsha256 = "abc"\nscopes = ["read"]\n')
    with pytest.raises(TokenConfigError):
        TokenStore.from_toml(path)
    with pytest.raises(TokenConfigError):
        TokenStore.from_toml(tmp_path / "missing.toml")


def test_non_loopback_without_tokens_warns(tmp_path, monkeypatch, caplog):
    import uvicorn

    from autoxgb.api import server

    # set-then-delete so monkeypatch removes what run_server writes to os.environ
    for name in ("AUTOXGB_API_TOKENS_FILE", "AUTOXGB_API_TOKENS", "AUTOXGB_ALLOWED_HOSTS"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("AUTOXGB_DATA_DIR", "")
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setattr(server, "setup_logger", lambda name, **k: logging.getLogger(name))
    with caplog.at_level(logging.WARNING, logger="autoxgb.studio"):
        server.run_server(host="0.0.0.0", data_dir=str(tmp_path / "d"))
    assert "without authentication" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="autoxgb.studio"):
        server.run_server(host="0.0.0.0", data_dir=str(tmp_path / "d"), insecure_no_auth=True)
        server.run_server(host="127.0.0.1", data_dir=str(tmp_path / "d"))
    assert "without authentication" not in caplog.text


def test_hash_token_command_round_trip(tmp_path):
    from typer.testing import CliRunner

    from autoxgb.cli.main import app

    result = CliRunner().invoke(app, ["hash-token", "--name", "alice", "--scope", "train"])
    assert result.exit_code == 0, result.output
    toml_text = result.stdout
    token = result.stderr.rsplit(":", 1)[1].strip()
    assert token not in toml_text
    path = tmp_path / "tokens.toml"
    path.write_text(toml_text)
    principal = TokenStore.from_toml(path).authenticate(token)
    assert principal is not None and principal.name == "alice"
    assert principal.scopes == {"read", "train"}

    bad = CliRunner().invoke(app, ["hash-token", "--scope", "root"])
    assert bad.exit_code == 2


@pytest.mark.parametrize("blank_name", ["", "   "])
def test_hash_token_command_rejects_blank_name(blank_name):
    from typer.testing import CliRunner

    from autoxgb.cli.main import app

    result = CliRunner().invoke(app, ["hash-token", "--name", blank_name])
    assert result.exit_code == 2
    assert "[[tokens]]" not in result.stdout
    assert "# token" not in result.stderr
