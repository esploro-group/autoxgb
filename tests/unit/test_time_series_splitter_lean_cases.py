"""Cross-check the Lean model against the Python row splitter (not another formula)."""

import json
import shutil
import subprocess
from itertools import product
from pathlib import Path

import pytest

from autoxgb.validation.splitter import TimeSeriesSplitter

LEAN = Path(__file__).resolve().parents[2] / "lean"


@pytest.mark.skipif(shutil.which("lake") is None, reason="Lake is needed for the Lean cross-check")
def test_row_split_matches_lean():
    result = subprocess.run(
        ["lake", "exe", "splitCases"],
        cwd=LEAN,
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    expected = set(product(range(10, 61), range(2, 5), (None, 1, 5), range(4), (False, True)))
    seen = set()
    for row in json.loads(result.stdout):
        key = row["n"], row["nSplits"], row["testSize"], row["gap"], row["expanding"]
        n, count, size, gap, expanding = key
        assert key in expected and key not in seen, key
        seen.add(key)
        splitter = TimeSeriesSplitter(
            n_splits=count, test_size=size, gap=gap, expanding_window=expanding
        )
        folds = row["folds"]
        if row["error"] is not None:
            assert (row["error"], folds) == ("insufficient", None), key
            with pytest.raises(ValueError, match="Not enough samples"):
                list(splitter.split(range(n)))
            continue

        actual = list(splitter.split(range(n)))
        assert len(actual) == len(folds), key
        for (train, test), (a, b, c, d) in zip(actual, folds, strict=True):
            assert train.tolist() == list(range(a, b)), key
            assert test.tolist() == list(range(c, d)), key

    assert seen == expected
