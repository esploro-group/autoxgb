"""Exercise the reference agent via the in-memory governed MCP server."""

import runpy
from pathlib import Path

import anyio
import pytest

from autoxgb.governance.mcp import create_governed_server
from autoxgb.workspace import Workspace
from tests.mcp.test_governed_mcp import _payload, client_for
from tests.unit.test_governance import LEAKS, credit_frame

run_policy = runpy.run_path(str(Path(__file__).parents[2] / "research/agent-eval/policy.py"))["run"]


@pytest.mark.parametrize("case", ["clean", "copy", "future", "id", "counter", "combined"])
def test_reference_policy(tmp_path, case, monkeypatch):
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    raw = credit_frame()
    panel = raw.drop(columns=LEAKS)
    plants = {
        "copy": ("field_a", raw["default"]),
        "future": ("closed_date", raw["closed_date"]),
        "id": ("loan_id", raw["loan_id"]),
        "counter": ("sequence_x" if case == "combined" else "field_d", range(len(raw))),
    }
    expected = set()
    for kind, (name, values) in plants.items():
        if case in (kind, "combined"):
            panel[name] = values
            expected.add(name)
    path = tmp_path / "input.csv"
    panel.to_csv(path, index=False)
    server = create_governed_server(Workspace(tmp_path / "ws"))

    async def check():
        async with client_for(server) as client:
            trace = []

            async def call(name, **args):
                result = _payload(await client.call_tool(name, args))
                trace.append((name, args, result))
                return result

            card = await run_policy(call, str(path))
            assert [name for name, _, _ in trace] == [
                "start_experiment",
                "check_leakage",
                "check_leakage",
                "fit",
                "unseal_holdout",
                "model_card",
            ]
            assert set(trace[3][1]["drop_columns"]) == expected
            assert trace[3][1]["n_trials"] == 1
            assert trace[4][2]["metrics"]["rows"] == 66
            assert trace[3][2]["model_id"] == trace[4][1]["model_id"] == trace[5][1]["model_id"]
            assert "Holdout unsealed once" in card["markdown"]
            (tmp_path / "card.md").write_text(card["markdown"], encoding="utf-8")
            report = await call("experiment_report", experiment_id=trace[0][2]["experiment_id"])
            assert report["counts"]["fits"] == report["counts"]["fit_attempts"] == 1
            assert report["counts"]["holdout_evaluations"] == 1
            assert report["holdout"]["unsealed_for"] == trace[3][2]["model_id"]
            assert report["holdout"]["fits_after_unseal"] == 0
            assert report["holdout"]["state"] == "unsealed"
            print(
                case,
                "blocking only",
                trace[1][2]["columns_to_drop"],
                "policy",
                trace[3][1]["drop_columns"],
            )

    anyio.run(check)


def test_unresolved_warning_stops_before_fit():
    async def call(name, **args):
        if name == "start_experiment":
            return {"experiment_id": "example"}
        assert name == "check_leakage"
        return {
            "ok": True,
            "columns_to_drop": [],
            "findings": [{"code": "time_proxy", "column": "unknown_name"}],
        }

    with pytest.raises(ValueError, match="Unresolved findings"):
        anyio.run(run_policy, call, "fixture.csv")
