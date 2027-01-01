"""Tests for adverse-action principal reason codes (SHAP folding, CLI, MCP, model card)."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from autoxgb.cli.main import app
from autoxgb.explainability.reason_codes import (
    compute_reason_codes,
    fold_shap_values,
    load_reason_code_table,
)
from autoxgb.reporting.model_card import ModelCardGenerator
from autoxgb.workspace import Workspace


def _make_credit_df(n: int = 300, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = np.round(rng.lognormal(10.8, 0.45, n), -2)
    dti = np.clip(rng.normal(0.35, 0.15, n), 0.0, 0.95)
    utilisation = np.clip(rng.beta(2, 3, n), 0.0, 1.0)
    delinquencies = rng.poisson(0.5, n)
    employment = rng.choice(
        ["employed", "self_employed", "unemployed", "retired"],
        n,
        p=[0.6, 0.15, 0.15, 0.10],
    )
    logit = (
        -2.2
        + 3.2 * (dti - 0.35)
        + 2.0 * (utilisation - 0.4)
        + 0.7 * delinquencies
        - 0.6 * (np.log(income) - 10.8)
        + 1.3 * (employment == "unemployed")
    )
    default = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))
    return pd.DataFrame(
        {
            "income": income,
            "debt_to_income_ratio": dti.round(3),
            "utilization_rate": utilisation.round(3),
            "delinquencies": delinquencies,
            "employment_status": employment,
            "default": default,
        }
    )


def test_fold_shap_values_preserves_additivity() -> None:
    shap_vals = np.array(
        [
            [0.4, -0.1, 0.25, -0.3, 0.5],
            [-0.2, 0.3, -0.05, 0.1, -0.4],
        ]
    )
    enc_cols = ["emp_employed", "emp_unemployed", "emp_retired", "income", "dti"]
    fmap = {
        "emp_employed": "employment_status",
        "emp_unemployed": "employment_status",
        "emp_retired": "employment_status",
        "income": "income",
        "dti": "dti",
    }
    cols, folded = fold_shap_values(shap_vals, enc_cols, fmap)
    assert cols == ["employment_status", "income", "dti"]
    np.testing.assert_allclose(folded[:, 0], [0.55, 0.05])
    np.testing.assert_allclose(folded.sum(axis=1), shap_vals.sum(axis=1))


def test_load_reason_code_table_yaml_csv_and_hash(tmp_path: Path) -> None:
    yaml_path = tmp_path / "codes.yaml"
    yaml_bytes = (
        b"debt_to_income_ratio:\n"
        b"  code: R01\n"
        b"  text: High debt-to-income ratio\n"
        b"employment_status:\n"
        b"  code: R02\n"
        b"  text: Employment status risk\n"
    )
    yaml_path.write_bytes(yaml_bytes)
    table, digest = load_reason_code_table(yaml_path)
    assert digest == hashlib.sha256(yaml_bytes).hexdigest()
    assert table["debt_to_income_ratio"] == ("R01", "High debt-to-income ratio")
    assert table["employment_status"] == ("R02", "Employment status risk")

    csv_path = tmp_path / "codes.csv"
    csv_bytes = (
        b"feature,code,text\n"
        b"debt_to_income_ratio,C01,Debt-to-income too high\n"
        b"delinquencies,C02,Prior delinquencies\n"
    )
    csv_path.write_bytes(csv_bytes)
    csv_table, csv_digest = load_reason_code_table(csv_path)
    assert csv_digest == hashlib.sha256(csv_bytes).hexdigest()
    assert csv_table["delinquencies"] == ("C02", "Prior delinquencies")

    with pytest.raises(ValueError, match="not found"):
        load_reason_code_table(tmp_path / "missing.yaml")
    bad_path = tmp_path / "codes.txt"
    bad_path.write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_reason_code_table(bad_path)


def test_load_reason_code_table_rejects_duplicate_feature_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "dup.csv"
    csv_path.write_bytes(b"feature,code,text\nincome,R1,Low income\nincome,R2,High debt\n")
    with pytest.raises(ValueError, match="Duplicate reason-code row for feature 'income'"):
        load_reason_code_table(csv_path)

    yaml_path = tmp_path / "dup.yaml"
    yaml_path.write_bytes(
        b"- feature: income\n"
        b"  code: R1\n"
        b"  text: Low income\n"
        b"- feature: income\n"
        b"  code: R2\n"
        b"  text: High debt\n"
    )
    with pytest.raises(ValueError, match="Duplicate reason-code row for feature 'income'"):
        load_reason_code_table(yaml_path)


def test_workspace_reason_codes_folds_categoricals_adverse_only_and_sums(tmp_path: Path) -> None:
    df = _make_credit_df(n=240, seed=11)
    train_csv = tmp_path / "train.csv"
    score_csv = tmp_path / "score.csv"
    df.iloc[:200].to_csv(train_csv, index=False)
    df.iloc[200:].drop(columns=["default"]).to_csv(score_csv, index=False)

    ws = Workspace(tmp_path / "ws")
    meta = ws.train(train_csv, target="default", task="classification", n_trials=2, n_splits=2)
    model_id = meta["model_id"]

    yaml_path = tmp_path / "codes.yaml"
    yaml_path.write_text(
        "debt_to_income_ratio:\n  code: AA01\n  text: Debt-to-income ratio too high\n"
        "employment_status:\n  code: AA02\n  text: Employment stability\n",
        encoding="utf-8",
    )
    expected_hash = hashlib.sha256(yaml_path.read_bytes()).hexdigest()

    out = ws.reason_codes(model_id, score_csv, max_reasons=4, codes=yaml_path)
    assert out["model_id"] == model_id
    assert out["n_rows"] == 40
    assert out["codes_sha256"] == expected_hash
    # Categorical dummies are folded back to a single input column.
    assert "employment_status" in out["input_features"]
    assert not any(f.startswith("employment_status_") for f in out["input_features"])

    for row in out["rows"]:
        # Folded SHAP contributions sum to model_output - base_value.
        folded_sum = sum(row["folded_contributions"].values())
        assert folded_sum == pytest.approx(row["model_output"] - row["base_value"], abs=1e-4)
        # Reasons are adverse-only, descending, unique per input column, <= max_reasons.
        reasons = row["reasons"]
        assert len(reasons) <= 4
        features = [r["feature"] for r in reasons]
        assert len(features) == len(set(features))
        assert not any(f.startswith("employment_status_") for f in features)
        contribs = [r["contribution"] for r in reasons]
        assert all(c > 0.0 for c in contribs)
        assert contribs == sorted(contribs, reverse=True)
        for r in reasons:
            if r["feature"] == "debt_to_income_ratio":
                assert r["code"] == "AA01"
                assert r["text"] == "Debt-to-income ratio too high"
            elif r["feature"] == "employment_status":
                assert r["code"] == "AA02"
                assert r["text"] == "Employment stability"
            else:
                # Fallback names the unmapped feature.
                assert r["feature"] in r["text"]


def test_reason_codes_batch_10000_rows(tmp_path: Path) -> None:
    train_df = _make_credit_df(n=250, seed=5)
    batch_df = _make_credit_df(n=10_000, seed=99).drop(columns=["default"])
    train_csv = tmp_path / "train.csv"
    train_df.to_csv(train_csv, index=False)

    ws = Workspace(tmp_path / "ws")
    meta = ws.train(train_csv, target="default", task="classification", n_trials=2, n_splits=2)
    trainer = ws.load_trainer(meta["model_id"])

    started = time.perf_counter()
    out = compute_reason_codes(trainer, batch_df, max_reasons=4)
    elapsed = time.perf_counter() - started

    assert out["n_rows"] == 10_000
    assert len(out["rows"]) == 10_000
    assert elapsed < 30.0
    for idx in (0, 4999, 9999):
        row = out["rows"][idx]
        assert sum(row["folded_contributions"].values()) == pytest.approx(
            row["model_output"] - row["base_value"], abs=1e-4
        )
        assert all(r["contribution"] > 0.0 for r in row["reasons"])


def test_cli_reasons_json_and_csv(tmp_path: Path) -> None:
    df = _make_credit_df(n=160, seed=3)
    train_csv = tmp_path / "train.csv"
    score_csv = tmp_path / "score.csv"
    df.iloc[:140].to_csv(train_csv, index=False)
    df.iloc[140:].drop(columns=["default"]).to_csv(score_csv, index=False)

    ws = Workspace(tmp_path / "ws")
    meta = ws.train(train_csv, target="default", task="classification", n_trials=2, n_splits=2)
    model_path = ws._model_dir(meta["model_id"]) / "model.pkl"
    codes_csv = tmp_path / "codes.csv"
    codes_csv.write_text("feature,code,text\ndebt_to_income_ratio,R1,High DTI\n", encoding="utf-8")

    runner = CliRunner()
    json_out = tmp_path / "reasons.json"
    res_json = runner.invoke(
        app,
        [
            "reasons",
            str(model_path),
            str(score_csv),
            "--max-reasons",
            "3",
            "--codes",
            str(codes_csv),
            "-o",
            str(json_out),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["n_rows"] == 20
    assert payload["codes_sha256"] == hashlib.sha256(codes_csv.read_bytes()).hexdigest()

    csv_out = tmp_path / "reasons.csv"
    res_csv = runner.invoke(
        app,
        [
            "reasons",
            str(model_path),
            str(score_csv),
            "--max-reasons",
            "2",
            "--codes",
            str(codes_csv),
            "-o",
            str(csv_out),
        ],
    )
    assert res_csv.exit_code == 0, res_csv.output
    with open(csv_out, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20
    assert "reason_1_code" in rows[0] and "reason_2_contribution" in rows[0]

    txt_out = tmp_path / "reasons.txt"
    res_txt = runner.invoke(
        app,
        ["reasons", str(model_path), str(score_csv), "-o", str(txt_out)],
    )
    assert res_txt.exit_code == 1, res_txt.output
    assert "Unsupported output format: .txt (expected .json or .csv)" in res_txt.output
    assert not txt_out.exists()

    score_bytes = score_csv.read_bytes()
    res_overwrite = runner.invoke(
        app,
        ["reasons", str(model_path), str(score_csv), "-o", str(score_csv)],
    )
    assert res_overwrite.exit_code == 1, res_overwrite.output
    assert "Output would overwrite an input file" in res_overwrite.output
    assert score_csv.read_bytes() == score_bytes

    codes_bytes = codes_csv.read_bytes()
    res_codes = runner.invoke(
        app,
        [
            "reasons",
            str(model_path),
            str(score_csv),
            "--codes",
            str(codes_csv),
            "-o",
            str(codes_csv),
        ],
    )
    assert res_codes.exit_code == 1, res_codes.output
    assert "Output would overwrite an input file" in res_codes.output
    assert codes_csv.read_bytes() == codes_bytes


def test_mcp_adverse_action_reasons(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    import anyio

    from autoxgb.mcp_server import create_server
    from tests.mcp.test_mcp_server import _payload, in_memory_client

    df = _make_credit_df(n=160, seed=4)
    train_csv = tmp_path / "train.csv"
    score_csv = tmp_path / "score.csv"
    df.iloc[:140].to_csv(train_csv, index=False)
    df.iloc[140:].drop(columns=["default"]).to_csv(score_csv, index=False)

    ws = Workspace(tmp_path / "ws")
    meta = ws.train(train_csv, target="default", task="classification", n_trials=2, n_splits=2)
    server = create_server(ws)

    async def run() -> None:
        async with in_memory_client(server) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            assert "adverse_action_reasons" in tools
            result = _payload(
                await client.call_tool(
                    "adverse_action_reasons",
                    {"model_id": meta["model_id"], "path": str(score_csv), "max_reasons": 3},
                )
            )
            assert result["n_rows"] == 20
            assert result["max_reasons"] == 3
            assert all(len(row["reasons"]) <= 3 for row in result["rows"])

    anyio.run(run)


def test_model_card_includes_adverse_action_reasons_non_causal_note() -> None:
    card = ModelCardGenerator(model_name="Credit Model", task_type="classification")
    md = card.generate()
    assert "## Adverse Action Reasons" in md
    assert "not causal" in md.lower()
