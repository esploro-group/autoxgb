"""PipelineEngine checks pipeline ids before touching pipeline files."""

import json

import pytest

from autoxgb.pipelines import PipelineEngine
from autoxgb.pipelines.engine import validate_pipeline_id
from autoxgb.pipelines.models import Pipeline
from autoxgb.storage import LocalStorage, StorageConfig

BAD_IDS = [
    "",
    ".",
    "..",
    "../x",
    "a/b",
    "a\\b",
    "/abs",
    "/tmp/x",
    "..\\x",
    ".hidden",
    "-dash",
    "a b",
    "a\x00b",
    "x" * 129,
]


@pytest.mark.parametrize(
    "good", ["abc", "churn-v2", "model_1.0", "0f8fad5b-d9cb-469f-a165-70867728950e"]
)
def test_accepts_plain_names(good):
    assert validate_pipeline_id(good) == good


def test_accepts_generated_ids():
    assert validate_pipeline_id(Pipeline().id)


@pytest.mark.parametrize("bad", BAD_IDS + [None, 5])
def test_rejects_unsafe_ids(bad):
    with pytest.raises(ValueError):
        validate_pipeline_id(bad)


@pytest.fixture
def engine(tmp_path):
    return PipelineEngine(output_dir=str(tmp_path / "pipelines"))


def test_round_trip_with_valid_id(engine):
    pipeline = Pipeline(id="churn-v2", name="churn")
    assert engine.save_pipeline(pipeline) == "churn-v2"
    assert (engine.output_dir / "pipeline_churn-v2.json").exists()

    fresh = PipelineEngine(output_dir=str(engine.output_dir))
    assert fresh.load_pipeline("churn-v2").name == "churn"
    assert [p.id for p in fresh.list_pipelines()] == ["churn-v2"]
    assert fresh.delete_pipeline("churn-v2") is True
    assert not (engine.output_dir / "pipeline_churn-v2.json").exists()


@pytest.mark.parametrize("bad", BAD_IDS)
def test_save_rejects_bad_id_without_writing(engine, tmp_path, bad):
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    with pytest.raises(ValueError):
        engine.save_pipeline(Pipeline(id=bad, name="x"))
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before
    assert bad not in engine._pipelines


@pytest.mark.parametrize("bad", BAD_IDS)
def test_load_rejects_bad_id(engine, bad):
    with pytest.raises(ValueError):
        engine.load_pipeline(bad)


def test_load_does_not_read_outside_output_dir(engine, tmp_path):
    outside = tmp_path / "pipeline_.json"
    outside.write_text(json.dumps(Pipeline(id="outside", name="outside").to_dict()))
    with pytest.raises(ValueError):
        engine.load_pipeline("../pipeline_")


@pytest.mark.parametrize("bad", BAD_IDS)
def test_delete_rejects_bad_id(engine, bad):
    with pytest.raises(ValueError):
        engine.delete_pipeline(bad)


def test_delete_does_not_remove_outside_output_dir(engine, tmp_path):
    outside = tmp_path / "pipeline_keep.json"
    outside.write_text("{}")
    with pytest.raises(ValueError):
        engine.delete_pipeline("../pipeline_keep")
    assert outside.exists()


def test_storage_backend_also_checked(tmp_path):
    storage = LocalStorage(StorageConfig(base_path=str(tmp_path / "store")))
    engine = PipelineEngine(output_dir=str(tmp_path / "out"), storage=storage)
    with pytest.raises(ValueError):
        engine.save_pipeline(Pipeline(id="../x", name="x"))
    with pytest.raises(ValueError):
        engine.load_pipeline("..")
    with pytest.raises(ValueError):
        engine.delete_pipeline("a/b")


def test_list_skips_invalid_ids_from_storage(tmp_path):
    storage = LocalStorage(StorageConfig(base_path=str(tmp_path / "store")))
    engine = PipelineEngine(output_dir=str(tmp_path / "out"), storage=storage)
    engine.save_pipeline(Pipeline(id="good", name="good"))
    storage.save("pipelines/.bad.json", Pipeline(id=".bad", name="bad").to_dict())
    assert [p.id for p in engine.list_pipelines()] == ["good"]
