"""Checks over the exact bytes that travel with a saved model."""

import hashlib
import hmac
import os
import warnings
from collections.abc import Callable
from pathlib import Path

SIDECARS = (".sha256", ".sig")


def model_checks(data: bytes) -> dict[str, bytes]:
    """Return hex-encoded SHA-256 and, when configured, HMAC-SHA256."""
    checks = {".sha256": hashlib.sha256(data).hexdigest().encode("ascii")}
    key = os.environ.get("AUTOXGB_MODEL_SIGNING_KEY")
    if key:
        checks[".sig"] = hmac.new(key.encode(), data, "sha256").hexdigest().encode("ascii")
    return checks


def check_model(data: bytes, read: Callable[[str], bytes | None], *, verify: bool) -> None:
    """Allow an explicit legacy opt-out only for a missing signature."""
    checks = model_checks(data)
    digest = read(".sha256")
    if digest is not None and not hmac.compare_digest(digest.strip(), checks[".sha256"]):
        raise ValueError("Model SHA-256 mismatch")
    if ".sig" in checks:
        signature = read(".sig")
        if signature is None:
            if verify:
                raise ValueError(
                    "Missing model signature (.sig) with AUTOXGB_MODEL_SIGNING_KEY set"
                )
            warnings.warn("Loading an unsigned legacy model", stacklevel=3)
        elif not hmac.compare_digest(signature.strip(), checks[".sig"]):
            raise ValueError("Model signature mismatch")
    elif digest is None:
        warnings.warn("Missing SHA-256 sidecar for legacy model", stacklevel=3)


def write_model(path: Path, data: bytes) -> None:
    checks = model_checks(data)
    path.write_bytes(data)
    for suffix, value in checks.items():
        Path(str(path) + suffix).write_bytes(value)
    if ".sig" not in checks:
        Path(str(path) + ".sig").unlink(missing_ok=True)


def read_model(path: Path, *, verify: bool) -> bytes:
    def read(suffix: str) -> bytes | None:
        try:
            return Path(str(path) + suffix).read_bytes()
        except FileNotFoundError:
            return None

    data = path.read_bytes()
    check_model(data, read, verify=verify)
    return data
