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
        ("governed_credit_scoring.py", "Declared out-of-time holdout"),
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
        timeout=60 if script == "governed_credit_scoring.py" else 600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert expected in result.stdout
    if script == "governed_credit_scoring.py":
        assert "blocked: LEAKAGE_DETECTED" in result.stdout
        assert "chargeoff_amount" in result.stdout
        assert "Unsealing the declared holdout once" in result.stdout
        assert "Development vs. OOT metrics:" in result.stdout
        assert "Model card Governance section" in result.stdout
        assert "state=sealed" in result.stdout
        assert "'state': 'unsealed'" in result.stdout or '"state": "unsealed"' in result.stdout
        assert "ledger_intact: True" in result.stdout
        assert "fits_in_experiment: 1" in result.stdout
        assert "fit_attempts_in_experiment: 2" in result.stdout
        cards = list(tmp_path.glob("workspace/experiments/*/cards/*.md"))
        assert len(cards) == 1
        card_text = cards[0].read_text(encoding="utf-8")
        assert "## Governance" in card_text
        assert "Holdout unsealed once" in card_text
        assert list(tmp_path.glob("workspace/models/*/model_card.md"))
        assert list(tmp_path.glob("workspace/experiments/*/inventory/*.json"))
        assert list(tmp_path.glob("workspace/experiments/*/ledger.jsonl"))
        return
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
