"""Each module must import cleanly on its own, in a fresh interpreter."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "autoxgb.narrative.generator",
        "autoxgb.mlops.performance_monitor",
        "autoxgb.mlops.notifications",
    ],
)
def test_module_imports_first(module):
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
