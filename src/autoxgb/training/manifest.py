"""Provenance captured once per fit, never reconstructed at save or load time."""

import hashlib
import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost

import autoxgb


def _git_commit() -> str | None:
    """Record the training project's HEAD when running in a Git checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _versions() -> dict[str, str]:
    return {
        "autoxgb": autoxgb.__version__,
        "xgboost": xgboost.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }


def _fingerprint(frame: pd.DataFrame) -> str:
    """Hash the ordered schema and row values, independent of CSV formatting and index."""
    schema = [(str(name), str(dtype)) for name, dtype in frame.dtypes.items()]
    digest = hashlib.sha256(json.dumps(schema, separators=(",", ":")).encode())
    rows = pd.util.hash_pandas_object(frame, index=False)
    digest.update(rows.to_numpy(dtype="<u8").tobytes())
    return digest.hexdigest()


def training_manifest(
    frame: pd.DataFrame, seed: int | None, period: list[Any] | None
) -> dict[str, Any]:
    return {
        "versions": _versions(),
        "platform": platform.platform(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "git_commit": _git_commit(),
        "data_sha256": _fingerprint(frame),
        "n_rows": len(frame),
        "time_range": period,
    }


def warn_on_version_change(manifest: dict[str, Any]) -> None:
    current = _versions()
    for package in ("autoxgb", "xgboost"):
        recorded = manifest.get("versions", {}).get(package)
        if recorded and recorded.split(".")[:2] != current[package].split(".")[:2]:
            logging.getLogger(__name__).warning(
                "Model trained with %s %s, installed version is %s. Predictions may differ.",
                package,
                recorded,
                current[package],
            )
