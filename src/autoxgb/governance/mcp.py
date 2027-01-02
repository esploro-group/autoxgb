"""A governed MCP server: experiments, counted fits, leakage checks and a sealed holdout.

Run over stdio::

    python -m autoxgb.governance.mcp
    python -m autoxgb.governance.mcp --home /path/to/workspace

It shares the workspace (``AUTOXGB_HOME``) with ``autoxgb mcp``, so models fitted
here are visible to ``list_models``, ``explain_model`` and ``predict`` there.

Refusals come back as ordinary results with ``ok: false`` and an ``error`` object
(``code``, ``message``, ``details``, ``next_actions``), so an agent can branch on the
code. ``fit`` returns a persistent ``job_id`` after validation; poll ``get_job`` for
progress and the final result, or call ``cancel_job`` to stop between trials.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import uuid
from collections.abc import Callable
from functools import partial, wraps
from pathlib import Path
from typing import Any, Literal

from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, StrictInt

from autoxgb import __version__
from autoxgb.governance.errors import GovernanceError
from autoxgb.governance.experiment import (
    GovernedExperiment,
    list_experiments,
    reserve_governed_fit_number,
)
from autoxgb.workspace import Workspace, WorkspaceError

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _ServerClass

    MCP_V2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _ServerClass

    MCP_V2 = False

INSTRUCTIONS = """\
Governed model building with AutoXGBoost. Every fit and hyperparameter trial is counted
in an experiment ledger, and the out-of-time holdout stays sealed until you unseal it once.
Flow: start_experiment (declare target, time_column and holdout_start) -> check_leakage ->
fit (returns a job_id; poll get_job and use cancel_job if needed) -> compare completed
development metrics -> unseal_holdout once for the final candidate -> model_card. When a
result has ok=false, read error.code and
error.next_actions: LEAKAGE_DETECTED describes blocking findings; strict entity overlap
requires an entity-disjoint holdout, not dropping or acknowledging the ID column.
HOLDOUT_SEALED means compare on development metrics; HOLDOUT_ALREADY_UNSEALED means the
one clean test is spent. Report the fit and trial counts with any metric. Outputs are
estimates; do not present them as credit decisions or advice.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


def _run_governed_fit(root: Path, allowed_dirs: list[Path], plan: dict[str, Any], job: Any) -> None:
    workspace = Workspace(root, allowed_dirs=list(allowed_dirs))
    exp = GovernedExperiment(plan["experiment_id"], workspace)
    exp.execute_prepared_fit(plan, plan["fit"], job=job, job_id=job.job_id)


def _finalize_governed_job(workspace: Workspace, row: dict[str, Any]) -> None:
    params = row["params"]
    attempt = params.get("_governed_fit")
    if not attempt:
        return
    result = row["result"]
    if result and result.get("_governed_finalized"):
        return

    exp = GovernedExperiment(attempt["experiment_id"], workspace)
    plan = attempt["plan"]
    fit_no = attempt["fit"]
    job_id = row["job_id"]
    status = row["status"]
    if status == "completed":
        payload = (result or {}).get("_governed_fit")
        if payload is None:
            raise RuntimeError(f"Completed governed job {job_id} has no fit finalization payload")
        entry_fields = dict(payload)
        entry_fields.pop("job_id", None)
        entry = exp.ledger.append_terminal_once("fit", job_id=job_id, **entry_fields)
        workspace.invalidate_experiment_index(exp.experiment_id)
        workspace._refresh_artefact(entry["model_id"])
        public = dict(result["_public_result"])
        public["ledger"] = exp._counts()
    else:
        error = row["error"] or {
            "cancelled": "Fit cancelled",
            "interrupted": "Fit interrupted because its server stopped",
        }.get(status, f"Fit {status}")
        exp.ledger.append_terminal_once(
            "fit_failed",
            job_id=job_id,
            fit=fit_no,
            params=plan["params"],
            data=plan["data"],
            error=error,
        )
        public = GovernanceError(
            error,
            code="FIT_FAILED",
            details={"fit": fit_no, "job_status": status},
            next_actions=["This attempt was counted. Check experiment_report before retrying."],
        ).to_dict()

    finalized = json.dumps({"_governed_finalized": True, "public": public})
    with sqlite3.connect(workspace.root / "jobs.db") as db, db:
        db.execute("UPDATE training_jobs SET result=? WHERE job_id=?", (finalized, job_id))


class _ExperimentSummary(BaseModel, extra="allow"):
    """Keep all declaration fields alongside the current ledger status."""

    experiment_id: str
    holdout_state: Literal["sealed", "unsealed"] | None
    fits: int
    fit_attempts: int
    ledger_intact: bool


class _ExperimentList(BaseModel, extra="allow"):
    ok: bool
    experiments: list[_ExperimentSummary] = Field(default_factory=list)


def _structured[T](func: Callable[..., T]) -> Callable[..., T | dict[str, Any]]:
    """Return refusals as ``{"ok": false, "error": {...}}`` instead of tool errors."""

    @wraps(func)
    def wrapped(*args: Any, **kwargs: Any) -> T | dict[str, Any]:
        try:
            return func(*args, **kwargs)
        except GovernanceError as exc:
            return exc.to_dict()
        except WorkspaceError as exc:
            return GovernanceError(str(exc), code="WORKSPACE_ERROR").to_dict()

    return wrapped


def register_governance_tools(
    mcp: Any,
    workspace: Workspace,
    jobs: Any,
    *,
    log_tool: Callable[[Callable[..., Any]], Callable[..., Any]] | None = None,
) -> None:
    """Register governed experiment tools on an existing MCP server."""
    ws = workspace
    jobs.runner.add_terminal_callback(partial(_finalize_governed_job, ws))

    def experiment(experiment_id: str) -> GovernedExperiment:
        return GovernedExperiment(experiment_id, ws)

    def _log(func: Callable[..., Any]) -> Callable[..., Any]:
        return log_tool(func) if log_tool is not None else func

    @mcp.tool(annotations=WRITES)
    @_log
    @_structured
    def start_experiment(
        path: str,
        target: str,
        time_column: str | None = None,
        holdout_start: str | None = None,
        holdout_end: str | None = None,
        id_columns: list[str] | None = None,
        name: str | None = None,
        entity_column: str | None = None,
        entity_disjoint: bool = False,
        availability: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Declare an experiment on a CSV/Parquet file. With time_column, holdout_start (ISO
        date) is required: rows on or after it are sealed out-of-time rows that no fit or
        metric can touch until unseal_holdout (through optional inclusive holdout_end). id_columns
        are excluded from every fit. With entity_column, compare distinct nonmissing IDs
        across development and the sealed window without evaluating holdout labels. The
        overlap share uses distinct nonmissing holdout IDs as its denominator (undefined
        if none). Overlap warns unless entity_disjoint is true, which blocks fit. Entity
        IDs are excluded from features and used to purge overlapping entities in internal
        development folds; development IDs must not be missing for training. availability
        maps columns to how long after time_column their value is known, as ISO 8601
        durations (P0D, P1M). Any lag above zero blocks the fit, whatever its gap;
        features without an entry are warnings."""
        exp = GovernedExperiment.start(
            path,
            target,
            time_column=time_column,
            holdout_start=holdout_start,
            holdout_end=holdout_end,
            entity_column=entity_column,
            entity_disjoint=entity_disjoint,
            id_columns=id_columns,
            availability=availability,
            name=name,
            workspace=ws,
        )
        return {"ok": True, **exp.spec}

    @mcp.tool(annotations=READ_ONLY)
    @_log
    @_structured
    def list_governed_experiments() -> _ExperimentList:
        """List experiments newest first with completed fits, attempts and holdout state
        (sealed, unsealed or null if no out-of-time window was declared)."""
        return _ExperimentList(ok=True, experiments=list_experiments(ws, include_status=True))

    @mcp.tool(annotations=WRITES)
    @_log
    @_structured
    def check_leakage(
        experiment_id: str,
        drop_columns: list[str] | None = None,
        evaluation_only_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Check the development rows for target leakage, post-dated columns, identifiers and
        row counters. With a declared entity_column, also check distinct nonmissing ID
        overlap between development and the sealed window without evaluating holdout labels.
        Errors block fit; each finding has a code, column and suggested_action.
        Findings on evaluation_only_columns are warnings. Pass the same columns to fit."""
        return (
            experiment(experiment_id).check_leakage(drop_columns, evaluation_only_columns).to_dict()
        )

    @mcp.tool(annotations=WRITES)
    @_log
    @_structured
    def fit(
        experiment_id: str,
        n_trials: int = 5,
        drop_columns: list[str] | None = None,
        acknowledged: dict[str, str] | None = None,
        n_splits: int = 5,
        gap: int | str = 0,
        metric: str | None = None,
        template: str | None = None,
        calibration: str | None = None,
        monotone_constraints: dict[str, int] | None = None,
        evaluation_only_columns: list[str] | None = None,
        min_group_size: StrictInt = 30,
    ) -> dict[str, Any]:
        """Validate and enqueue a fit on development rows only; never trains on the sealed holdout.

        Returns a job_id promptly after validation. Poll get_job for progress and the final
        result; cancel_job requests cancellation between trials. Leakage errors are returned
        before a job is accepted. Failed, cancelled, or interrupted jobs record one fit_failed
        entry. Strict entity overlap cannot be acknowledged or resolved by dropping the ID
        column. For binary classification, evaluation_only_columns stay out of training.
        Holdout group metrics appear only after the out-of-time unseal."""
        kwargs: dict[str, Any] = {"n_splits": n_splits, "gap": gap}
        for key, value in {
            "metric": metric,
            "template": template,
            "calibration": calibration,
            "monotone_constraints": monotone_constraints,
        }.items():
            if value is not None:
                kwargs[key] = value
        exp = experiment(experiment_id)
        plan = exp.prepare_fit(
            n_trials=n_trials,
            drop_columns=drop_columns,
            acknowledged=acknowledged,
            evaluation_only_columns=evaluation_only_columns,
            min_group_size=min_group_size,
            **kwargs,
        )
        job_id = uuid.uuid4().hex
        attempt: dict[str, Any] = {"experiment_id": experiment_id, "fit": None, "plan": plan}
        job_params = {
            "experiment_id": experiment_id,
            "n_trials": n_trials,
            "drop_columns": drop_columns,
            "acknowledged": acknowledged,
            **kwargs,
            "evaluation_only_columns": evaluation_only_columns,
            "min_group_size": min_group_size,
            "_governed_fit": attempt,
        }

        def reserve(db: sqlite3.Connection, key: str) -> None:
            fit_no = reserve_governed_fit_number(db, experiment_id, key, exp.ledger)
            attempt["fit"] = fit_no
            plan["fit"] = fit_no

        jobs.runner.submit(
            partial(_run_governed_fit, ws.root, ws.allowed_dirs, plan),
            job_params,
            prepare_job=reserve,
            job_id=job_id,
        )
        return jobs.get(job_id).view()

    @mcp.tool(annotations=READ_ONLY)
    @_log
    @_structured
    def experiment_report(experiment_id: str) -> dict[str, Any]:
        """Counts of fits, attempts, trials and leakage checks; each fit's features and
        development metrics and finite completed objective score summaries (loss
        objectives are negated); holdout state, any declared entity overlap summary and,
        once unsealed, the OOT metrics."""
        return experiment(experiment_id).report()

    @mcp.tool(annotations=WRITES)
    @_log
    @_structured
    def unseal_holdout(experiment_id: str, model_id: str, reason: str) -> dict[str, Any]:
        """Unseal the out-of-time holdout ONCE for the chosen model and return its OOT
        metrics. Irreversible: a second call returns HOLDOUT_ALREADY_UNSEALED. Choose the
        model on development metrics first and give the reason for choosing it."""
        return experiment(experiment_id).unseal(model_id, reason)

    @mcp.tool(annotations=WRITES)
    @_log
    @_structured
    def model_card(
        experiment_id: str,
        model_id: str,
        intended_use: list[str] | None = None,
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Write a Markdown model card and a model inventory record for a model in this
        experiment, each with a governance section: fit and trial counts, leakage findings,
        dropped and acknowledged columns, holdout state, any declared entity overlap
        summary and OOT metrics."""
        return experiment(experiment_id).model_card(model_id, intended_use, limitations)


def create_governed_server(workspace: Workspace | None = None) -> Any:
    """Build the governed MCP server; separate from ``main`` so tests can drive it in memory."""
    ws = workspace or Workspace()
    from autoxgb.mcp_server import JobManager, register_job_tools

    jobs = JobManager(ws, max_workers=int(os.environ.get("AUTOXGB_MCP_WORKERS", "1")))
    if MCP_V2:
        mcp = _ServerClass("autoxgb-governed", instructions=INSTRUCTIONS, version=__version__)
    else:
        mcp = _ServerClass("autoxgb-governed", instructions=INSTRUCTIONS)
    mcp._autoxgb_jobs = jobs
    register_job_tools(mcp, jobs)
    register_governance_tools(mcp, ws, jobs)
    return mcp


def main(argv: list[str] | None = None) -> None:
    from autoxgb.mcp_server import _run_stdio

    parser = argparse.ArgumentParser(
        prog="python -m autoxgb.governance.mcp", description="Governed AutoXGBoost MCP server"
    )
    parser.add_argument("--home", default=None, help="Workspace (default $AUTOXGB_HOME)")
    args = parser.parse_args(argv)
    os.environ.setdefault("AUTOXGB_PROGRESS_BAR", "0")
    server = create_governed_server(Workspace(args.home) if args.home else Workspace())
    try:
        _run_stdio(server)
    finally:
        server._autoxgb_jobs.runner.close()


if __name__ == "__main__":
    main()
