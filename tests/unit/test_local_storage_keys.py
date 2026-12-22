"""LocalStorage keeps every key inside its base folder."""

import pytest

from autoxgb.storage.base import StorageConfig
from autoxgb.storage.local import LocalStorage


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(StorageConfig(base_path=str(tmp_path / "store")))


def test_normal_keys_work(storage):
    storage.save("pipelines/p1.json", {"a": 1}, content_type="application/json")
    assert storage.load_json("pipelines/p1.json") == {"a": 1}
    assert storage.exists("pipelines/p1.json")


@pytest.mark.parametrize(
    "key", ["../outside.json", "pipelines/../../outside.json", "/tmp/abs.json"]
)
def test_keys_outside_base_are_rejected(storage, key):
    with pytest.raises(ValueError, match="inside the storage folder"):
        storage.save(key, {"a": 1}, content_type="application/json")
    with pytest.raises(ValueError):
        storage.exists(key)
