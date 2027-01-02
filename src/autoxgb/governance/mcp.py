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
import shutil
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
    governed_model_artifact_matches,
    governed_fit_staging_dir,
    governed_fit_unseal_lock,
    list_experiments,
    publish_governed_model,
    reserve_governed_fit_number,
)
from autoxgb.workspace import Workspace, WorkspaceError

from mcp.server.mcpserver import MCPServer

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


class _PermanentGovernedFinalizationError(Exception):
    """Persist an error result when a governed fit can no longer be reconciled."""


def _run_governed_fit(root: Path, allowed_dirs: list[Path], plan: dict[str, Any], job: Any) -> None:
    workspace = Workspace(root, allowed_dirs=list(allowed_dirs))
    exp = GovernedExperiment(plan["experiment_id"], workspace)
    exp.execute_prepared_fit(plan, plan["fit"], job=job, job_id=job.job_id)


def _reserve_governed_fit_for_acceptance(
    db: sqlite3.Connection,
    experiment: GovernedExperiment,
    job_id: str,
    plan: dict[str, Any],
) -> int:
    fit_no = reserve_governed_fit_number(db, experiment.experiment_id, job_id, experiment.ledger)
    plan["fit"] = fit_no
    plan["after_unseal"] = experiment.holdout is not None and not experiment.holdout.is_sealed
    return fit_no


def _governed_finalization_failure(fit_no: int | None, status: str, message: str) -> dict[str, Any]:
    return GovernanceError(
        f"Governed fit could not be finalized safely: {message}",
        code="FIT_FINALIZATION_FAILED",
        details={"fit": fit_no, "job_status": status},
        next_actions=[
            "Inspect the experiment ledger and model artifact; do not treat this job as a "
            "successful fit."
        ],
    ).to_dict()


def _finalize_governed_job(workspace: Workspace, row: dict[str, Any]) -> None:
    job_id = row["job_id"]
    if "_governed_fit" not in row["params"]:
        return
    staging_root = governed_fit_staging_dir(workspace, job_id)
    with sqlite3.connect(workspace.root / "jobs.db") as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        stored = db.execute(
            "SELECT status,params,result,error FROM training_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if stored is None:
            raise RuntimeError(f"Governed fit job {job_id} disappeared before finalization")

        status = stored["status"]
        params = json.loads(stored["params"])
        attempt = params.get("_governed_fit")
        try:
            result = json.loads(stored["result"]) if stored["result"] else None
        except json.JSONDecodeError:
            result = None
        if not isinstance(result, dict):
            result = None
        if result and result.get("_governed_finalized") is True:
            return
        if (
            not isinstance(attempt, dict)
            or not attempt
            or not isinstance(attempt.get("experiment_id"), str)
        ):
            public = _governed_finalization_failure(
                None, status, "the persisted governed fit attempt is missing or invalid"
            )
        else:
            exp = GovernedExperiment(attempt["experiment_id"], workspace)
            plan = attempt.get("plan")
            fit_no = attempt.get("fit")
            terminal = [
                entry
                for entry in exp.ledger.entries()
                if entry.get("job_id") == job_id and entry.get("event") in {"fit", "fit_failed"}
            ]
            if len(terminal) > 1:
                public = _governed_finalization_failure(
                    fit_no, status, "multiple terminal ledger entries exist for this job"
                )
            elif (
                not isinstance(plan, dict)
                or not isinstance(fit_no, int)
                or isinstance(fit_no, bool)
            ):
                public = _governed_finalization_failure(
                    fit_no if isinstance(fit_no, int) else None,
                    status,
                    "the persisted fit plan or fit number is invalid",
                )
            else:
                existing = terminal[0] if terminal else None
                try:
                    if status == "completed":
                        payload = result.get("_governed_fit") if result else None
                        if not isinstance(payload, dict):
                            raise _PermanentGovernedFinalizationError(
                                "the completed job has no valid fit finalization payload"
                            )
                        entry_fields = dict(payload)
                        payload_job_id = entry_fields.pop("job_id", job_id)
                        if payload_job_id != job_id:
                            raise _PermanentGovernedFinalizationError(
                                "the fit payload job_id does not match the queue job"
                            )
                        model_id = entry_fields.get("model_id")
                        model_sha256 = entry_fields.get("model_sha256")
                        if (
                            not isinstance(model_id, str)
                            or not model_id
                            or Path(model_id).name != model_id
                            or "/" in model_id
                            or "\\" in model_id
                            or not isinstance(model_sha256, str)
                            or len(model_sha256) != 64
                        ):
                            raise _PermanentGovernedFinalizationError(
                                "the fit payload has an invalid model id or artifact hash"
                            )
                        staged_model = staging_root / "models" / model_id
                        destination = workspace.models_dir / model_id
                        destination_matches = governed_model_artifact_matches(
                            destination, model_id, model_sha256
                        )
                        staged_matches = governed_model_artifact_matches(
                            staged_model, model_id, model_sha256
                        )

                        if existing and existing["event"] == "fit_failed":
                            public = _governed_fit_failure(
                                exp,
                                job_id,
                                fit_no,
                                plan,
                                status,
                                existing["error"],
                                existing=existing,
                            )
                        elif existing and existing["event"] == "fit":
                            if (
                                existing.get("model_id") != model_id
                                or existing.get("model_sha256") != model_sha256
                            ):
                                raise _PermanentGovernedFinalizationError(
                                    "the fit ledger entry does not match the persisted result"
                                )
                            if not destination_matches and not (
                                not destination.exists() and staged_matches
                            ):
                                raise _PermanentGovernedFinalizationError(
                                    "no matching published or staged model artifact exists"
                                )
                            entry = existing
                            published_model = publish_governed_model(
                                workspace, model_id, staged_model, model_sha256
                            )
                            if not governed_model_artifact_matches(
                                published_model, model_id, model_sha256
                            ):
                                raise _PermanentGovernedFinalizationError(
                                    "the published model artifact is missing or invalid"
                                )
                            workspace.invalidate_experiment_index(exp.experiment_id)
                            workspace._refresh_artefact(model_id)
                            public = dict(
                                (result or {}).get("_public_result")
                                or exp._fit_result(plan, fit_no, entry)
                            )
                            public["ledger"] = exp._counts()
                        elif destination_matches or (not destination.exists() and staged_matches):
                            entry = exp.ledger.append_terminal_once(
                                "fit", job_id=job_id, **entry_fields
                            )
                            existing = entry
                            if (
                                entry.get("model_id") != model_id
                                or entry.get("model_sha256") != model_sha256
                            ):
                                raise _PermanentGovernedFinalizationError(
                                    "the durable fit ledger entry does not match the result"
                                )
                            published_model = publish_governed_model(
                                workspace, model_id, staged_model, model_sha256
                            )
                            if not governed_model_artifact_matches(
                                published_model, model_id, model_sha256
                            ):
                                raise _PermanentGovernedFinalizationError(
                                    "the published model artifact is missing or invalid"
                                )
                            workspace.invalidate_experiment_index(exp.experiment_id)
                            workspace._refresh_artefact(model_id)
                            public = dict(
                                (result or {}).get("_public_result")
                                or exp._fit_result(plan, fit_no, entry)
                            )
                            public["ledger"] = exp._counts()
                        else:
                            public = _governed_fit_failure(
                                exp,
                                job_id,
                                fit_no,
                                plan,
                                status,
                                "Completed governed fit has no matching staged model artifact",
                                existing=existing,
                            )
                    elif existing and existing["event"] == "fit":
                        raise _PermanentGovernedFinalizationError(
                            f"the job is {status} but already has a successful fit ledger entry"
                        )
                    else:
                        error = stored["error"] or {
                            "cancelled": "Fit cancelled",
                            "interrupted": "Fit interrupted because its server stopped",
                        }.get(status, f"Fit {status}")
                        public = _governed_fit_failure(
                            exp, job_id, fit_no, plan, status, error, existing=existing
                        )
                except _PermanentGovernedFinalizationError as exc:
                    if existing and existing["event"] == "fit":
                        public = _governed_finalization_failure(fit_no, status, str(exc))
                    else:
                        public = _governed_fit_failure(
                            exp, job_id, fit_no, plan, status, str(exc), existing=existing
                        )

        public_error = public.get("error") if isinstance(public, dict) else None
        preserve_staging = (
            isinstance(public_error, dict) and public_error.get("code") == "FIT_FINALIZATION_FAILED"
        )
        if staging_root.exists() and not preserve_staging:
            shutil.rmtree(staging_root)
        finalized = json.dumps({"_governed_finalized": True, "public": public})
        db.execute("UPDATE training_jobs SET result=? WHERE job_id=?", (finalized, job_id))


def _governed_fit_failure(
    experiment: GovernedExperiment,
    job_id: str,
    fit_no: int,
    plan: dict[str, Any],
    status: str,
    error: str,
    *,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry = existing or experiment.ledger.append_terminal_once(
        "fit_failed",
        job_id=job_id,
        fit=fit_no,
        params=plan["params"],
        data=plan["data"],
        error=error,
    )
    if entry["event"] != "fit_failed":
        raise RuntimeError(f"Governed fit job {job_id} already has a successful fit entry")
    return GovernanceError(
        entry["error"],
        code="FIT_FAILED",
        details={"fit": fit_no, "job_status": status},
        next_actions=["This attempt was counted. Check experiment_report before retrying."],
    ).to_dict()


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
    jobs.runner.add_terminal_callback(
        partial(_finalize_governed_job, ws), skip_finalized_governed=True
    )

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
        result; cancel_job requests cancellation between trials. The after_unseal flag is
        snapshotted atomically when the job is accepted. Unsealing is refused while this
        experiment has active or unfinalized fit jobs. Leakage errors are returned before a
        job is accepted. Failed, cancelled, or interrupted jobs record one fit_failed entry.
        Strict entity overlap cannot be acknowledged or resolved by dropping the ID column.
        For binary classification, evaluation_only_columns stay out of training. Holdout
        group metrics appear only after the out-of-time unseal."""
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
            fit_no = _reserve_governed_fit_for_acceptance(db, exp, key, plan)
            attempt["fit"] = fit_no

        with governed_fit_unseal_lock(ws, experiment_id):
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
        metrics. Refused with GOVERNED_FITS_PENDING while this experiment has an active
        fit or a terminal fit awaiting ledger finalization. Irreversible: a second call
        returns HOLDOUT_ALREADY_UNSEALED. Choose the model on development metrics first
        and give the reason for choosing it."""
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
    mcp: Any = MCPServer("autoxgb-governed", instructions=INSTRUCTIONS, version=__version__)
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
