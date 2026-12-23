"""Studio API: /api/pipelines/{pipeline_id} handles malformed ids as not found."""

import pytest
from fastapi.testclient import TestClient

from autoxgb.api.server import create_app
from autoxgb.pipelines import PipelineEngine
from autoxgb.pipelines.models import Pipeline


@pytest.fixture
def client(tmp_path):
    data_dir = tmp_path / "data"
    app = create_app(data_dir=str(data_dir))
    PipelineEngine(output_dir=str(data_dir / "pipelines")).save_pipeline(
        Pipeline(id="churn-v2", name="churn")
    )
    return TestClient(app)


def test_get_pipeline_by_valid_id(client):
    response = client.get("/api/pipelines/churn-v2")
    assert response.status_code == 200
    assert response.json()["name"] == "churn"


def test_get_unknown_pipeline_is_404(client):
    assert client.get("/api/pipelines/missing").status_code == 404


@pytest.mark.parametrize("bad", [".hidden", "-x", "a%5Cb", "a%20b"])
def test_get_malformed_pipeline_id_is_404(client, bad):
    response = client.get(f"/api/pipelines/{bad}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Pipeline not found"}
