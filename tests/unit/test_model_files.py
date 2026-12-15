"""Checks travel with model bytes, independently of the training manifest."""

import hashlib
import hmac
import pickle
from pathlib import Path
from unittest.mock import Mock

import pytest

from autoxgb import AutoXGBTrainer
from autoxgb.storage import LocalStorage, StorageConfig

KEY = "AUTOXGB_MODEL_SIGNING_KEY"


@pytest.fixture
def model(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)
    trainer = AutoXGBTrainer(n_trials=1)
    trainer.model = "test model"
    return trainer


def test_signed_round_trip_and_unsigned_overwrite(model, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    monkeypatch.setenv(KEY, "test-only")
    model.save(path)
    data = path.read_bytes()
    digest = tmp_path / "model.pkl.sha256"
    signature = tmp_path / "model.pkl.sig"
    assert digest.read_text().strip() == hashlib.sha256(data).hexdigest()
    assert signature.read_text().strip() == hmac.digest(b"test-only", data, "sha256").hex()
    assert AutoXGBTrainer.load(path).model == model.model
    monkeypatch.delenv(KEY)
    model.model = "another model"
    model.save(path)
    assert not signature.exists()
    assert digest.read_text().strip() == hashlib.sha256(path.read_bytes()).hexdigest()
    assert AutoXGBTrainer.load(path).model == model.model


@pytest.mark.parametrize("case", ["changed bytes", "wrong key", "missing signature"])
def test_mismatch_stops_before_loading(model, tmp_path, monkeypatch, case):
    path = tmp_path / "model.pkl"
    monkeypatch.setenv(KEY, "test-only")
    model.save(path)
    if case == "changed bytes":
        path.write_bytes(path.read_bytes() + b"extra")
    elif case == "wrong key":
        monkeypatch.setenv(KEY, "different-test-key")
    else:
        (tmp_path / "model.pkl.sig").unlink()
    loader = Mock(side_effect=AssertionError("unexpected deserialisation"))
    monkeypatch.setattr(pickle, "load", loader)
    with pytest.raises(ValueError, match="SHA-256" if case == "changed bytes" else "signature"):
        AutoXGBTrainer.load(path)
    loader.assert_not_called()


def test_legacy_without_signature_requires_opt_in_with_key(model, tmp_path, monkeypatch):
    path = tmp_path / "legacy.pkl"
    model.save(path)
    (tmp_path / "legacy.pkl.sha256").unlink()
    with pytest.warns(UserWarning, match="SHA-256"):
        assert AutoXGBTrainer.load(path).model == model.model
    monkeypatch.setenv(KEY, "test-only")
    with pytest.raises(ValueError, match="signature"):
        AutoXGBTrainer.load(path)
    with pytest.warns(UserWarning, match="unsigned"):
        assert AutoXGBTrainer.load(path, verify=False).model == model.model


def test_legacy_option_still_checks_present_signature(model, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    monkeypatch.setenv(KEY, "test-only")
    model.save(path)
    monkeypatch.setenv(KEY, "another-test-key")
    with pytest.raises(ValueError, match="signature"):
        AutoXGBTrainer.load(path, verify=False)


def test_model_storage(model, tmp_path, monkeypatch):
    store = LocalStorage(StorageConfig(base_path=str(tmp_path)))
    assert store.load_model("run") is None
    monkeypatch.setenv(KEY, "test-only")
    source = tmp_path / "source.pkl"
    model.save(source)
    data = source.read_bytes()
    target = Path(store.save_model("run", data))
    for suffix in (".sha256", ".sig"):
        assert Path(str(target) + suffix).read_bytes() == Path(str(source) + suffix).read_bytes()
    assert store.load_model("run") == data
    assert AutoXGBTrainer.load(target).model == model.model
    monkeypatch.setenv(KEY, "different-test-key")
    with pytest.raises(ValueError, match="signature"):
        store.load_model("run")
    monkeypatch.setenv(KEY, "test-only")
    target.write_bytes(data + b"extra")
    with pytest.raises(ValueError, match="SHA-256"):
        store.load_model("run")
    monkeypatch.delenv(KEY)
    store.save_model("run", data)
    assert not Path(str(target) + ".sig").exists()
    assert store.delete_model("run")
    assert not list(target.parent.iterdir())
    monkeypatch.setenv(KEY, "test-only")
    store.save_model("run", data)
    assert store.delete_model("run")
    assert not list(target.parent.iterdir())
