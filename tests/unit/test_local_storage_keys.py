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


@pytest.mark.parametrize("prefix", ["../", "..", "pipelines/../../"])
def test_list_prefix_outside_base_is_rejected(storage, tmp_path, prefix):
    (tmp_path / "outside.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="inside the storage folder"):
        storage.list(prefix=prefix)


def test_list_absolute_prefix_is_rejected(storage, tmp_path):
    with pytest.raises(ValueError, match="inside the storage folder"):
        storage.list(prefix=str(tmp_path))


def test_list_normal_prefixes_still_work(storage):
    storage.save("pipelines/p1.json", {"a": 1}, content_type="application/json")
    storage.save("models/m1.pkl", b"model", content_type="application/octet-stream")
    assert storage.list(prefix="pipelines/") == ["pipelines/p1.json"]
    assert storage.list(prefix="models/m1") == ["models/m1.pkl"]
    assert storage.list() == ["models/m1.pkl", "pipelines/p1.json"]
