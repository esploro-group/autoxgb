"""Regression tests for S3Storage.delete returning False for missing keys."""

import sys
import types

import pytest

from autoxgb.storage.base import StorageConfig, StorageType
from autoxgb.storage.s3 import S3Storage


class _FakeClientError(Exception):
    def __init__(self, code: str = "404"):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _StubS3Client:
    def __init__(self, existing_keys=None):
        self.existing_keys = set(existing_keys or [])
        self.head_calls = []
        self.delete_calls = []

    def head_object(self, Bucket, Key):
        self.head_calls.append((Bucket, Key))
        if Key not in self.existing_keys:
            raise _FakeClientError("404")
        return {}

    def delete_object(self, Bucket, Key):
        self.delete_calls.append((Bucket, Key))
        self.existing_keys.discard(Key)
        return {}


@pytest.fixture
def make_s3_storage(monkeypatch):
    def _factory(existing_keys=None, base_path="autoxgb/"):
        client = _StubS3Client(existing_keys=existing_keys)

        boto3_mod = types.ModuleType("boto3")
        boto3_mod.client = lambda service, **kwargs: client

        botocore_mod = types.ModuleType("botocore")
        botocore_exc_mod = types.ModuleType("botocore.exceptions")
        botocore_exc_mod.ClientError = _FakeClientError
        botocore_mod.exceptions = botocore_exc_mod

        monkeypatch.setitem(sys.modules, "boto3", boto3_mod)
        monkeypatch.setitem(sys.modules, "botocore", botocore_mod)
        monkeypatch.setitem(sys.modules, "botocore.exceptions", botocore_exc_mod)

        config = StorageConfig(
            storage_type=StorageType.S3,
            bucket="test-bucket",
            base_path=base_path,
        )
        return S3Storage(config), client

    return _factory


def test_delete_missing_key_returns_false_without_calling_delete_object(make_s3_storage):
    storage, client = make_s3_storage()

    assert storage.delete("pipelines/missing.json") is False
    assert client.head_calls == [("test-bucket", "autoxgb/pipelines/missing.json")]
    assert client.delete_calls == []


def test_delete_model_missing_returns_false_without_calling_delete_object(make_s3_storage):
    storage, client = make_s3_storage()

    assert storage.delete_model("nope") is False
    assert client.head_calls == [("test-bucket", "autoxgb/models/nope.pkl")]
    assert client.delete_calls == []


def test_delete_existing_key_calls_delete_object_and_returns_true(make_s3_storage):
    storage, client = make_s3_storage(existing_keys={"autoxgb/pipelines/present.json"})

    assert storage.delete("pipelines/present.json") is True
    assert client.head_calls == [("test-bucket", "autoxgb/pipelines/present.json")]
    assert client.delete_calls == [("test-bucket", "autoxgb/pipelines/present.json")]
