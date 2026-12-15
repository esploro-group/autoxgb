"""Studio always uses local responses, even when the Python provider is configured."""

import sys
from unittest.mock import Mock

from fastapi.testclient import TestClient

from autoxgb.api.server import create_app


def test_studio_chat_stays_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTOXGB_LLM_MODEL", "example")
    monkeypatch.setenv("AUTOXGB_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("AUTOXGB_LLM_API_KEY", "example")
    sdk = Mock()
    for name in ("openai", "anthropic", "boto3"):
        monkeypatch.setitem(sys.modules, name, sdk)
    with TestClient(create_app(data_dir=str(tmp_path))) as client:
        response = client.post("/api/chat", json={"message": "help", "context": {}})
    assert response.status_code == 200
    assert response.json()["intent"] == "help"
    assert sdk.mock_calls == []
