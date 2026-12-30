"""Regression tests for storage keys and listed IDs."""

from pathlib import PureWindowsPath

from autoxgb.storage.base import StorageConfig
from autoxgb.storage.local import LocalStorage


def test_list_filters_windows_paths_with_forward_slash_prefix(tmp_path, monkeypatch):
    class WindowsListingPath(PureWindowsPath):
        def resolve(self):
            return self

        def exists(self):
            return self == PureWindowsPath("store/pipelines")

        def rglob(self, pattern):
            return iter([self / "daily.json", self / "weekly.json"])

        def is_file(self):
            return True

    storage = LocalStorage(StorageConfig(base_path=str(tmp_path)))
    monkeypatch.setattr(storage, "base_path", WindowsListingPath("store"))

    assert storage.list(prefix="pipelines/daily") == ["pipelines/daily.json"]


def test_list_preserves_embedded_suffixes(tmp_path):
    storage = LocalStorage(StorageConfig(base_path=str(tmp_path)))

    pipeline_id = "daily.json-v2"
    model_id = "churn.pkl-v2"
    run_id = "r.json.1"

    storage.save_pipeline(pipeline_id, {"id": pipeline_id})
    storage.save_model(model_id, b"model-bytes")
    storage.save_run(run_id, {"id": run_id})

    listed_pipelines = storage.list_pipelines()
    listed_models = storage.list_models()
    listed_runs = storage.list_runs()

    assert listed_pipelines == [pipeline_id]
    assert listed_models == [model_id]
    assert listed_runs == [run_id]
    assert storage.load_pipeline(listed_pipelines[0]) == {"id": pipeline_id}
    assert storage.load_run(listed_runs[0]) == {"id": run_id}


def test_list_round_trips_uuid_style_ids(tmp_path):
    storage = LocalStorage(StorageConfig(base_path=str(tmp_path)))

    pipeline_id = "550e8400-e29b-41d4-a716-446655440000"
    model_id = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
    run_id = "f47ac10b-58cc-4372-a567-0e02b2c3d479"

    storage.save_pipeline(pipeline_id, {"id": pipeline_id})
    storage.save_model(model_id, b"weights")
    storage.save_run(run_id, {"id": run_id, "pipeline_id": pipeline_id})

    assert storage.list_pipelines() == [pipeline_id]
    assert storage.list_models() == [model_id]
    assert storage.list_runs(pipeline_id=pipeline_id) == [run_id]
