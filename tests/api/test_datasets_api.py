"""Dataset upload and preview through the Studio API."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autoxgb.api.server import create_app


@pytest.mark.parametrize(
    "filename, stored",
    [
        ("data.csv", ".csv"),
        ("DATA.CSV", ".csv"),
        ("data.parquet", ".parquet"),
        ("data.PARQUET", ".parquet"),
        ("data.pq", ".parquet"),
    ],
)
def test_dataset_preview_and_stats_use_first_100_rows(tmp_path, filename, stored):
    frame = pd.DataFrame({"value": range(101)})
    if stored == ".parquet":
        pytest.importorskip("pyarrow")
        data = frame.to_parquet(index=False)
    else:
        data = frame.to_csv(index=False).encode()

    with TestClient(create_app(str(tmp_path))) as client:
        upload = client.post("/api/datasets", files={"file": (filename, data)})
        assert upload.status_code == 200, upload.text
        assert upload.json()["rows"] == 101
        dataset_url = f"/api/datasets/{upload.json()['id']}"
        detail = client.get(dataset_url)
        assert detail.status_code == 200
        result = detail.json()
        assert client.post(f"{dataset_url}/analyze").status_code == 200

    assert result["filename"] == filename
    assert Path(result["filepath"]).suffix == stored

    assert result["preview"] == [{"value": i} for i in range(100)]
    assert result["stats"]["value"]["count"] == 100
    assert result["stats"]["value"]["mean"] == 49.5


@pytest.mark.parametrize("filename", ["data.txt", "data.csv.gz", "csv"])
def test_unsupported_dataset_suffix_is_refused(tmp_path, filename):
    with TestClient(create_app(str(tmp_path))) as client:
        upload = client.post("/api/datasets", files={"file": (filename, b"value\n1\n")})
        assert upload.status_code == 400
        assert upload.json()["detail"] == "Only .csv, .parquet and .pq files are supported"
        assert client.get("/api/datasets").json() == []
    assert list((tmp_path / "datasets").iterdir()) == []
