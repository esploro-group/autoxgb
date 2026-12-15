"""The offline examples in examples/ run end to end (with one Optuna trial)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "script, expected",
    [
        ("fraud_detection.py", "Alert budget on the holdout"),
        ("credit_scoring.py", "largest contributions to the default score"),
        ("sklearn_api.py", "TimeSeriesSplit ROC AUC"),
    ],
)
def test_offline_example_runs(tmp_path, script, expected):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "AUTOXGB_PROGRESS_BAR": "0"}
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / script),
            "--n-trials",
            "1",
            "--workdir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert expected in result.stdout
    if script != "sklearn_api.py":
        assert "Template check: valid=True" in result.stdout
        assert list(tmp_path.glob("workspace/models/*/model_card.md"))
        return

    data = json.loads((tmp_path / "sklearn-results.json").read_text(encoding="utf-8"))
    assert data["classes"] == [0, 1]
    assert len(data["cv_roc_auc"]) == 3
    assert all(0 <= value <= 1 for value in data["cv_roc_auc"])
    assert data["prediction_timestamps"] == sorted(set(data["prediction_timestamps"]))
    assert len(data["predict_proba"]) == len(data["prediction_timestamps"]) == 12
    assert data["last_training_timestamp"] < data["prediction_timestamps"][0]
    for negative, positive in data["predict_proba"]:
        assert 0 <= negative <= 1 and 0 <= positive <= 1
        assert negative + positive == pytest.approx(1, abs=1e-6)
