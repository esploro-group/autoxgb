"""Studio API cross-origin policy (issue #11).

The API has no authentication, so a page on another site must not be able to read
or change Studio data through the user's browser.
"""

import io

import pytest
from fastapi.testclient import TestClient

from autoxgb.api.security import LOOPBACK_HOSTS, allowed_hosts_from_env, validate_origins
from autoxgb.api.server import create_app, get_app

EVIL = "https://evil.example"
STUDIO = "http://localhost:3000"
CSV = b"x,target\n1,0\n2,1\n3,0\n4,1\n"


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(data_dir=str(tmp_path / "data")))


def _upload(client, headers=None):
    return client.post(
        "/api/datasets",
        files={"file": ("d.csv", io.BytesIO(CSV), "text/csv")},
        headers=headers or {},
    )


def test_other_origin_cannot_read(client):
    r = client.get("/api/datasets", headers={"Origin": EVIL})
    assert r.status_code == 403
    assert "access-control-allow-origin" not in r.headers


def test_other_origin_preflight_is_not_approved(client):
    r = client.options(
        "/api/models/1",
        headers={"Origin": EVIL, "Access-Control-Request-Method": "DELETE"},
    )
    assert r.status_code == 403
    assert "access-control-allow-origin" not in r.headers
    assert "access-control-allow-methods" not in r.headers


def test_other_origin_simple_post_is_refused_before_it_runs(client):
    # A multipart form post needs no preflight, so CORS alone would let it through.
    assert _upload(client, {"Origin": EVIL}).status_code == 403
    assert client.get("/api/datasets").json() == []


def test_opaque_null_origin_is_refused(client):
    assert client.get("/api/datasets", headers={"Origin": "null"}).status_code == 403


def test_studio_dev_server_origin_is_allowed(client):
    r = client.get("/api/datasets", headers={"Origin": STUDIO})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == STUDIO
    assert "access-control-allow-credentials" not in r.headers

    pre = client.options(
        "/api/models/1",
        headers={"Origin": STUDIO, "Access-Control-Request-Method": "DELETE"},
    )
    assert pre.status_code == 200
    assert pre.headers["access-control-allow-origin"] == STUDIO
    assert "DELETE" in pre.headers["access-control-allow-methods"]

    assert _upload(client, {"Origin": STUDIO}).status_code == 200


def test_same_origin_and_non_browser_requests_are_allowed(client):
    # Same origin, e.g. the /docs page served by the API itself.
    assert client.get("/api/datasets", headers={"Origin": "http://testserver"}).status_code == 200
    # No Origin header: curl, scripts.
    assert client.get("/api/datasets").status_code == 200


def test_configured_origin_replaces_the_default(tmp_path):
    custom = "http://localhost:5173"
    client = TestClient(create_app(data_dir=str(tmp_path / "data"), cors_origins=[custom + "/"]))
    r = client.get("/api/datasets", headers={"Origin": custom})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == custom
    assert client.get("/api/datasets", headers={"Origin": STUDIO}).status_code == 403
    assert client.get("/api/datasets", headers={"Origin": EVIL}).status_code == 403


@pytest.mark.parametrize("origins", [["*"], ["localhost:3000"], ["ftp://x.example"]])
def test_wildcard_and_malformed_origins_are_rejected(tmp_path, origins):
    with pytest.raises(ValueError):
        create_app(data_dir=str(tmp_path / "data"), cors_origins=origins)


@pytest.mark.parametrize(
    "host, ok",
    [
        ("127.0.0.1:8000", True),
        ("localhost:8000", True),
        ("[::1]:8000", True),
        ("evil.example:8000", False),  # DNS rebinding: evil.example resolves to 127.0.0.1
        ("localhost.evil.example", False),
    ],
)
def test_host_header_check_blocks_dns_rebinding(tmp_path, host, ok):
    app = create_app(data_dir=str(tmp_path / "data"), allowed_hosts=list(LOOPBACK_HOSTS))
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    # The rebinding page is same-origin with itself, so its Origin matches its Host.
    r = client.get("/api/datasets", headers={"Host": host, "Origin": f"http://{host}"})
    assert (r.status_code == 200) is ok


def test_get_app_reads_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AUTOXGB_CORS_ORIGINS", "http://localhost:5173, http://studio.lan:3000")
    monkeypatch.delenv("AUTOXGB_ALLOWED_HOSTS", raising=False)
    client = TestClient(get_app(), base_url="http://127.0.0.1:8000")
    assert client.get("/api/datasets", headers={"Origin": "http://studio.lan:3000"}).is_success
    assert client.get("/api/datasets", headers={"Origin": STUDIO}).status_code == 403
    # Default Host check: loopback only.
    other = TestClient(get_app(), base_url="http://evil.example:8000")
    assert other.get("/api/datasets").status_code == 403


def test_allowed_hosts_env(monkeypatch):
    monkeypatch.delenv("AUTOXGB_ALLOWED_HOSTS", raising=False)
    assert allowed_hosts_from_env() == list(LOOPBACK_HOSTS)
    monkeypatch.setenv("AUTOXGB_ALLOWED_HOSTS", "*")
    assert allowed_hosts_from_env() is None
    monkeypatch.setenv("AUTOXGB_ALLOWED_HOSTS", "studio.lan,10.0.0.5")
    assert allowed_hosts_from_env() == ["studio.lan", "10.0.0.5"]


def test_validate_origins_normalises():
    assert validate_origins(["HTTP://LocalHost:3000/", "http://localhost:3000", " "]) == [
        "http://localhost:3000"
    ]
