"""File extension handling for pipeline load_data steps."""

import pandas as pd
import pytest

from autoxgb.pipelines.engine import PipelineEngine
from autoxgb.pipelines.models import PipelineStep, StepType


def load_data_step(filepath):
    return PipelineStep(
        id="load",
        name="load_data",
        step_type=StepType.LOAD_DATA,
        config={"filepath": str(filepath)},
    )


def test_load_data_uppercase_csv(tmp_path):
    csv_path = tmp_path / "DATA.CSV"
    csv_path.write_text("a,b\n1,2\n3,4\n")
    context = {}

    output = PipelineEngine(output_dir=str(tmp_path))._handle_load_data(
        load_data_step(csv_path), context
    )

    assert output == {"rows": 2, "columns": 2, "columns_list": ["a", "b"]}
    assert list(context["df"].columns) == ["a", "b"]
    assert context["filepath"] == str(csv_path)


@pytest.mark.parametrize("filename", ["data.pq", "data.PQ", "data.Parquet"])
def test_load_data_parquet_extensions(tmp_path, monkeypatch, filename):
    parquet_path = tmp_path / filename
    parquet_path.write_bytes(b"")
    expected = pd.DataFrame({"x": [10, 20]})
    seen = []

    def fake_read_parquet(path):
        seen.append(path)
        return expected

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    context = {}

    output = PipelineEngine(output_dir=str(tmp_path))._handle_load_data(
        load_data_step(parquet_path), context
    )

    assert seen == [parquet_path]
    assert output == {"rows": 2, "columns": 1, "columns_list": ["x"]}
    pd.testing.assert_frame_equal(context["df"], expected)


def test_load_data_uppercase_excel(tmp_path, monkeypatch):
    excel_path = tmp_path / "DATA.XLSX"
    excel_path.write_bytes(b"")
    expected = pd.DataFrame({"y": [1]})
    seen = []

    def fake_read_excel(path):
        seen.append(path)
        return expected

    monkeypatch.setattr(pd, "read_excel", fake_read_excel)
    context = {}

    output = PipelineEngine(output_dir=str(tmp_path))._handle_load_data(
        load_data_step(excel_path), context
    )

    assert seen == [excel_path]
    assert output == {"rows": 1, "columns": 1, "columns_list": ["y"]}


def test_load_data_unsupported_extension_raises(tmp_path):
    txt_path = tmp_path / "data.txt"
    txt_path.write_text("hello")

    with pytest.raises(ValueError, match=r"Unsupported file format: \.txt"):
        PipelineEngine(output_dir=str(tmp_path))._handle_load_data(load_data_step(txt_path), {})
