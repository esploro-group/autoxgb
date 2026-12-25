"""Dataset upload and preview through the Studio API."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autoxgb.api.server import create_app


@pytest.mark.parametrize("extension", ["csv", "parquet"])
def test_dataset_preview_and_stats_use_first_100_rows(tmp_path, extension):
    frame = pd.DataFrame({"value": range(101)})
    if extension == "parquet":
        pytest.importorskip("pyarrow")
        data = frame.to_parquet(index=False)
    else:
        data = frame.to_csv(index=False).encode()

    with TestClient(create_app(str(tmp_path))) as client:
        upload = client.post("/api/datasets", files={"file": (f"data.{extension}", data)})
        assert upload.status_code == 200
        assert upload.json()["rows"] == 101
        detail = client.get(f"/api/datasets/{upload.json()['id']}")
        assert detail.status_code == 200
        result = detail.json()

    assert result["preview"] == [{"value": i} for i in range(100)]
    assert result["stats"]["value"]["count"] == 100
    assert result["stats"]["value"]["mean"] == 49.5
