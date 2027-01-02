"""AutoXGBoost MCP server.

Exposes the AutoXGBoost workspace to MCP clients (Claude Code, Claude Desktop,
Cursor, VS Code, OpenAI Agents SDK, LangChain, ...).

Run::

    autoxgb mcp                                   # stdio (default)
    autoxgb mcp --transport streamable-http --port 8765

Training is long-running, so ``train_model`` returns a ``job_id`` straight away
(or waits up to ``wait_seconds``); poll ``get_job`` for progress. Jobs run in bounded
subprocesses. Status and results live in the workspace SQLite database.

Environment:
    AUTOXGB_HOME          workspace directory (default ``~/.autoxgb``)
    AUTOXGB_ALLOWED_DIRS  optional ``os.pathsep``-separated allowlist of data dirs
    AUTOXGB_MCP_WORKERS   concurrent training jobs (default 1)
    AUTOXGB_API_TOKENS_FILE  optional hashed bearer tokens for the HTTP transports
                          (see ``autoxgb/api/auth.py``); unset means no authentication
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import time
import uuid
from functools import partial, wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from mcp.types import ToolAnnotations
from pydantic import Field, StrictInt

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _ServerClass

    MCP_V2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _ServerClass

    MCP_V2 = False

from autoxgb import __version__
from autoxgb._jobs import JobRunner, Worker
from autoxgb.governance.errors import GovernanceError
from autoxgb.governance.mcp import register_governance_tools
from autoxgb.utils.logger import request_id, setup_logger
from autoxgb.workspace import Workspace, WorkspaceError, list_templates

INSTRUCTIONS = """\
AutoXGBoost trains, explains and documents XGBoost models on tabular files (CSV/Parquet).
Typical flow: profile_dataset -> train_model (returns job_id) -> get_job until status is
'completed' -> get_model / explain_model / generate_model_card / predict.
For time-ordered data (prices, factor panels, loan vintages, transactions) ALWAYS pass
time_column to reserve the latest rows for an out-of-time holdout. Walk-forward
tuning is the default. Purged k-fold tuning can train on later rows. Metrics estimate
performance on held-out data. Never present model output as investment advice.
A model fitted in a governed experiment keeps its out-of-time holdout sealed here too:
compare_models on sealed rows returns ok=false with error.code HOLDOUT_SEALED, and
predict, check_stability, explain_model and adverse_action_reasons on those rows are
recorded in its ledger. For a governed workflow, use start_experiment -> check_leakage ->
fit (returns a job_id; poll get_job or cancel_job) -> unseal_holdout (once, after
selecting on development metrics) -> model_card.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
# Scoring/explanation tools carry readOnlyHint=False because they append
# holdout_scored audit entries for governed models, while staying in the HTTP
# ``read`` scope so read-only MCP tokens match REST ``POST /api/models/{id}/predict``.
READ_SCOPE_TOOLS: frozenset[str] = frozenset({"predict", "explain_model", "adverse_action_reasons"})


@dataclass
class Job:
    job_id: str
    params: dict[str, Any]
    status: Literal[
        "queued", "running", "cancelling", "cancelled", "interrupted", "completed", "failed"
    ] = "queued"
    created_at: str = field(default_factory=lambda: _now())
    started_at: str | None = None
    finished_at: str | None = None
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None

    def view(self) -> dict[str, Any]:
        d = asdict(self)
        if "_governed_fit" in self.params:
            d["params"] = {
                key: value for key, value in self.params.items() if not key.startswith("_")
            }
            if self.result and self.result.get("_governed_finalized"):
                d["result"] = self.result["public"]
            else:
                d["result"] = None
            return d
        if self.status == "completed" and self.result:
            r = self.result
            d["result"] = {
                k: r.get(k)
                for k in (
                    "model_id",
                    "name",
                    "task",
                    "metrics",
                    "walk_forward",
                    "validation",
                    "manifest",
                )
            } | {"shap_top_features": (r.get("shap_importance") or [])[:5]}
        return d


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


logger = logging.getLogger("autoxgb.mcp")


def _log_tool(func):
    """Correlate the call with its background job, without logging arguments."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        token = request_id.set(uuid.uuid4().hex)
        try:
            logger.info("Tool %s", func.__name__)
            return func(*args, **kwargs)
        finally:
            request_id.reset(token)

    return wrapped


def _train(root: Path, allowed_dirs: list[Path], params: dict[str, Any], job: Worker) -> None:
    # Keep partial files outside the model registry. Publish the whole directory
    # (model, sidecars and metadata) in one rename on the same filesystem.
    with TemporaryDirectory(dir=root) as staging:
        temporary = Workspace(staging, allowed_dirs=list(allowed_dirs))
        result = temporary.train(**params, progress_callback=job.progress)
        model = result["model_id"]

        def publish(db: sqlite3.Connection) -> None:
            (temporary.models_dir / model).rename(root / "models" / model)

        job.finish(publish, result)


class JobManager:
    def __init__(self, workspace: Workspace, max_workers: int = 1) -> None:
        self.workspace = workspace
        self.runner = JobRunner(workspace.root / "jobs.db", logger, max_workers)

    def submit(self, params: dict[str, Any]) -> Job:
        job_id = uuid.uuid4().hex[:12]
        logger.info("Training queued", extra={"job_id": job_id})
        self.runner.submit(
            partial(_train, self.workspace.root, self.workspace.allowed_dirs, params),
            params,
            job_id=job_id,
        )
        return self.get(job_id)

    def get(self, job_id: str) -> Job:
        rows = self.runner.records(job_id)
        if not rows:
            raise WorkspaceError(f"Unknown job id: {job_id!r}")
        return Job(**rows[0])

    def wait(self, job: Job, seconds: float) -> Job:
        deadline = time.monotonic() + max(0.0, seconds)
        while job.status in ("queued", "running", "cancelling") and time.monotonic() < deadline:
            time.sleep(0.1)
            job = self.get(job.job_id)
        return job


def register_job_tools(
    mcp: Any,
    jobs: JobManager,
    *,
    log_tool: Any = None,
) -> None:
    """Register the shared persistent-job status and cancellation tools."""
    wrap = log_tool or (lambda func: func)

    @mcp.tool(annotations=READ_ONLY)
    @wrap
    def get_job(job_id: str) -> dict[str, Any]:
        """Status and progress for a training job, including its final result or error."""
        return jobs.get(job_id).view()

    @mcp.tool(annotations=WRITES)
    @wrap
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Request cancellation between trials. Poll get_job to see whether it or completion won."""
        jobs.get(job_id)
        jobs.runner.cancel(job_id)
        return jobs.get(job_id).view()

    @mcp.tool(annotations=READ_ONLY)
    @wrap
    def list_jobs() -> list[dict[str, Any]]:
        """List jobs in this workspace, most recent first."""
        out = []
        for row in jobs.runner.records():
            job = Job(**row)
            result = job.result or {}
            if result.get("_governed_finalized"):
                result = result["public"]
            elif "_governed_fit" in job.params:
                result = {}
            out.append(
                {
                    key: job.view()[key]
                    for key in ("job_id", "status", "created_at", "finished_at", "progress")
                }
                | {"model_id": result.get("model_id"), "error": job.error}
            )
        return out


def create_server(
    workspace: Workspace | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> Any:
    """Build the MCP server (``MCPServer`` on mcp 2.x, ``FastMCP`` on 1.x).

    Separated from ``main`` so tests can drive it in-memory.
    """
    setup_logger(logger.name, stderr=True)
    ws = workspace or Workspace()
    jobs = JobManager(ws, max_workers=int(os.environ.get("AUTOXGB_MCP_WORKERS", "1")))
    if MCP_V2:
        mcp = _ServerClass("autoxgb", instructions=INSTRUCTIONS, version=__version__)
    else:
        mcp = _ServerClass("autoxgb", instructions=INSTRUCTIONS, host=host, port=port)
    mcp._autoxgb_jobs = jobs
    mcp._autoxgb_http = {"host": host, "port": port}

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def profile_dataset(path: str, target: str | None = None) -> dict[str, Any]:
        """Profile a CSV/Parquet file: shape, column types, missingness, duplicates,
        data-quality score, likely time columns and (if target given) class balance or
        target distribution plus the suggested task. Call this before train_model."""
        return ws.profile_dataset(path, target)

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def list_domain_templates() -> list[dict[str, Any]]:
        """List domain templates (e.g. finance_credit_scoring, finance_fraud_detection)
        with their required/optional feature names, the column names they flag as
        sensitive, their headline metrics and any alert budget. Pass a template name to
        train_model to check the data and apply its feature engineering; templates do
        not set hyperparameters."""
        return list_templates()

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def train_model(
        path: str,
        target: str,
        task: Literal["auto", "classification", "regression"] = "auto",
        time_column: str | None = None,
        n_trials: int = 20,
        n_splits: int = 5,
        gap: int | str = 0,
        test_size: float = 0.2,
        metric: str | None = None,
        template: str | None = None,
        name: str | None = None,
        wait_seconds: float = 0,
        split_by: Literal["row", "period"] = "row",
        entity_column: str | None = None,
        pruning: bool = False,
        n_jobs: int | None = None,
        device: Literal["cpu", "cuda"] | None = None,
        optuna_jobs: int = 1,
        early_stopping_rounds: int | None = None,
        monotone_constraints: dict[str, StrictInt] | None = None,
        evaluation_only_columns: list[str] | None = None,
        min_group_size: StrictInt = 30,
        cv: Literal["walk_forward", "purged_kfold"] = "walk_forward",
        label_horizon: Annotated[StrictInt, Field(ge=0)] = 0,
        embargo: Annotated[StrictInt, Field(ge=0)] = 0,
    ) -> dict[str, Any]:
        """Start training an XGBoost model with Optuna hyperparameter search.

        Returns a job_id immediately; poll get_job(job_id). Set wait_seconds (max 300)
        to block until done for small datasets.

        - time_column: order rows by this column and hold out the latest observations.
        - cv: "walk_forward" (default) uses only earlier rows in each tuning fold.
          "purged_kfold" requires time_column and may train on rows after the test window.
        - label_horizon: for purged k-fold, how far each label extends in split_by units.
        - embargo: extra units to skip after the last test label ends in purged k-fold.
        - entity_column: with time_column, omit test IDs from each training window.
        - gap: integer count or a duration such as "1D" with time_column.
        - split_by: count the test_size fraction and integer gaps in rows (default) or use
          "period" with time_column to keep each observed timestamp together.
        - metric: classification f1_score (default) | roc_auc | accuracy | log_loss;
          regression rmse (default) | mae | r2_score.
        - pruning: stop weak trials after at least half the tuning folds.
        - early_stopping_rounds: positive patience within each walk-forward fold.
        - evaluation_only_columns: excluded before training. Show binary holdout group
          metrics on the model card for groups with at least min_group_size rows.
        - monotone_constraints: numeric feature names mapped to 1 (non-decreasing)
          or -1 (non-increasing).
        - n_jobs: threads per XGBoost model. device: cpu or cuda.
        - optuna_jobs: concurrent trials (default 1).
        - template: optional domain template name from list_domain_templates.
        """
        params = dict(
            data_path=path,
            target=target,
            task=task,
            time_column=time_column,
            split_by=split_by,
            cv=cv,
            label_horizon=label_horizon,
            embargo=embargo,
            entity_column=entity_column,
            n_trials=max(1, min(int(n_trials), 500)),
            pruning=pruning,
            n_jobs=n_jobs,
            device=device,
            optuna_jobs=optuna_jobs,
            early_stopping_rounds=early_stopping_rounds,
            evaluation_only_columns=evaluation_only_columns,
            min_group_size=min_group_size,
            monotone_constraints=monotone_constraints,
            n_splits=n_splits,
            gap=gap,
            test_size=test_size,
            metric=metric,
            template=template,
            name=name,
        )
        # Fail fast on obvious input errors instead of inside the job
        ws.resolve_data_path(path)
        job = jobs.submit(params)
        if wait_seconds:
            job = jobs.wait(job, min(float(wait_seconds), 300.0))
        return job.view()

    register_job_tools(mcp, jobs, log_tool=_log_tool)

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def list_models() -> list[dict[str, Any]]:
        """List trained models in the workspace with task, target, validation strategy
        and holdout metrics."""
        return ws.list_models()

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def get_model(model_id: str) -> dict[str, Any]:
        """Full training record for a model: validation scheme (train/holdout periods,
        fold boundaries), holdout metrics, per-fold tuning metrics, best
        hyperparameters, SHAP importance and input columns."""
        return ws.get_model(model_id)

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def inventory(model_id: str) -> dict[str, Any]:
        """Return saved model evidence and fields requiring institution input."""
        return ws.inventory(model_id)

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def predict(
        model_id: str,
        path: str | None = None,
        records: list[dict[str, Any]] | None = None,
        max_rows: int = 100,
        id_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Predict with a trained model. Give either a CSV/Parquet path or inline
        records (list of {column: value}). Classification also returns class
        probabilities. At most max_rows predictions are returned. With id_columns,
        records in the result pairs each prediction with those input columns."""
        return ws.predict(
            model_id, data_path=path, records=records, max_rows=max_rows, id_columns=id_columns
        )

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def compare_models(
        champion: str,
        challenger: str,
        path: str,
        target: str,
        time_column: str | None = None,
        benchmark_train: str | None = None,
    ) -> dict[str, Any]:
        """Compare two workspace model IDs on one labelled CSV or Parquet holdout.
        Save the latest paired results for the champion's inventory.
        Optionally fit a logistic benchmark on a separate earlier file.
        For a governed model, rows in its sealed out-of-time holdout are refused with
        ok=false and error.code HOLDOUT_SEALED; after the unseal they are recorded."""
        try:
            return ws.compare(
                champion,
                challenger,
                path,
                target=target,
                time_column=time_column,
                benchmark_train=benchmark_train,
            )
        except GovernanceError as exc:
            return exc.to_dict()

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def check_stability(model_id: str, path: str) -> dict[str, Any]:
        """Compare score and numeric feature distributions with the training sample.
        Save the latest PSI for inventory and return PSI values and a Markdown report.
        No outcome column is required."""
        return ws.monitor(model_id, path)

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def explain_model(
        model_id: str,
        path: str | None = None,
        top_k: int = 10,
        row_index: int | None = None,
    ) -> dict[str, Any]:
        """SHAP explanation. Without path: global mean |SHAP| importance computed on the
        held-out set at training time. With path: recompute on that data; add row_index
        for a single-row breakdown (base value + top contributions)."""
        return ws.explain(model_id, data_path=path, top_k=top_k, row_index=row_index)

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def adverse_action_reasons(
        model_id: str,
        path: str,
        max_reasons: int = 4,
        codes: str | None = None,
    ) -> dict[str, Any]:
        """Principal adverse-action reasons per row: fold encoded SHAP contributions back
        to input columns, keep only positive (adverse) contributions ranked by size up to
        max_reasons, and optionally map features through a YAML or CSV reason-code table."""
        return ws.reason_codes(model_id, path, max_reasons=max_reasons, codes=codes)

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def generate_model_card(
        model_id: str,
        intended_use: list[str] | None = None,
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate a Markdown model card (data, validation scheme, holdout and
        walk-forward metrics, SHAP features, hyperparameters, limitations) and save it
        next to the model. Includes any aggregate holdout group report requested
        during training. Returns the markdown and its path."""
        return ws.model_card(model_id, intended_use=intended_use, limitations=limitations)

    register_governance_tools(mcp, ws, jobs, log_tool=_log_tool)

    @mcp.resource("autoxgb://models", mime_type="application/json")
    def models_resource() -> list[dict[str, Any]]:
        """Trained models in the workspace."""
        return ws.list_models()

    @mcp.resource("autoxgb://models/{model_id}/card", mime_type="text/markdown")
    def model_card_resource(model_id: str) -> str:
        """Model card for a trained model."""
        return ws.model_card(model_id)["markdown"]

    @mcp.prompt()
    def walk_forward_study(path: str, target: str, time_column: str) -> str:
        """Plan and run a leakage-free walk-forward study on a time-ordered dataset."""
        return (
            f"Profile {path} with target {target!r}. Then train with time_column="
            f"{time_column!r}, n_splits=5 and a gap that covers the label horizon. "
            "Report the out-of-time holdout metrics next to the walk-forward mean and std, "
            "flag folds that disagree, list the top SHAP features, and generate a model card. "
            "Be explicit that these are historical estimates, not forecasts of returns."
        )

    mcp._autoxgb_jobs = jobs  # exposed for tests
    return mcp


def _lowlevel(mcp: Any) -> Any:
    return mcp._lowlevel_server if MCP_V2 else mcp._mcp_server


def _run_stdio(mcp: Any) -> None:
    """Run over stdio with stray ``print`` output redirected to stderr.

    The MCP protocol owns stdout; any library that prints would corrupt it. We keep a
    private duplicate of fd 1 for the protocol and point fd 1 (and ``sys.stdout``) at
    stderr for everything else.
    """
    import io

    import anyio
    from mcp.server.stdio import stdio_server

    # Reserve stdin for MCP. A spawned worker must not inherit the pipe
    # while the server is blocked waiting for its next JSON-RPC request.
    input_fd = os.dup(sys.stdin.fileno())
    with open(os.devnull, "rb") as empty:
        os.dup2(empty.fileno(), sys.stdin.fileno())
    proto_in = anyio.wrap_file(
        io.TextIOWrapper(os.fdopen(input_fd, "rb"), encoding="utf-8", errors="replace")
    )
    proto_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    proto_out = anyio.wrap_file(
        io.TextIOWrapper(
            os.fdopen(proto_fd, "wb", buffering=0), encoding="utf-8", write_through=True
        )
    )

    async def _serve() -> None:
        async with stdio_server(stdin=proto_in, stdout=proto_out) as (read_stream, write_stream):
            server = _lowlevel(mcp)
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(_serve)


def http_app(mcp: Any, kind: str = "streamable-http", tokens: Any = None) -> Any:
    """The ASGI app for an HTTP transport, wrapped in a bearer-token guard if ``tokens``.

    The MCP SDK's own Host/Origin checks (DNS-rebinding protection) stay in place:
    the guard wraps the SDK's app rather than replacing it.
    """
    from autoxgb.api.auth import MCPTokenGuard, mcp_tool_scope

    host, port = mcp._autoxgb_http["host"], mcp._autoxgb_http["port"]
    factory = mcp.sse_app if kind == "sse" else mcp.streamable_http_app
    if MCP_V2:  # pragma: no cover - mcp 2.x takes the bind address here
        try:
            app = factory(host=host, port=port)
        except TypeError:
            app = factory()
    else:
        app = factory()
    if tokens is None:
        return app
    return MCPTokenGuard(app, tokens, mcp_tool_scope(mcp, read_tools=READ_SCOPE_TOOLS))


def main(
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    home: str | None = None,
    insecure_no_auth: bool = False,
) -> None:
    from autoxgb.api.auth import NO_AUTH_WARNING, load_token_store
    from autoxgb.api.security import is_loopback_host

    os.environ.setdefault("AUTOXGB_PROGRESS_BAR", "0")
    is_http = transport in ("streamable-http", "http", "sse")
    tokens = load_token_store() if is_http else None
    ws = Workspace(home) if home else Workspace()
    mcp = create_server(ws, host=host, port=port)
    logger.info("Starting MCP server %s over %s", __version__, transport)
    if is_http and tokens is None and not is_loopback_host(host) and not insecure_no_auth:
        logger.warning(NO_AUTH_WARNING.format(service="The MCP server", host=host))
    try:
        if transport == "stdio":
            _run_stdio(mcp)
        elif is_http:
            kind = "sse" if transport == "sse" else "streamable-http"
            if tokens is not None:
                import uvicorn

                logger.info("Bearer-token authentication on (%d tokens)", len(tokens))
                uvicorn.run(http_app(mcp, kind, tokens), host=host, port=port)
            elif MCP_V2:
                mcp.run(kind, host=host, port=port)
            else:
                mcp.run(transport=kind)
        else:
            raise SystemExit(f"Unknown transport {transport!r}")
    finally:
        mcp._autoxgb_jobs.runner.close()


def cli() -> None:
    """Console-script entry point: ``autoxgb-mcp [--transport ...]``."""
    import argparse

    p = argparse.ArgumentParser(prog="autoxgb-mcp", description="AutoXGBoost MCP server")
    p.add_argument(
        "--transport",
        default=os.environ.get("AUTOXGB_MCP_TRANSPORT", "stdio"),
        choices=["stdio", "streamable-http", "http", "sse"],
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--home", default=None, help="Workspace directory (default $AUTOXGB_HOME or ~/.autoxgb)"
    )
    p.add_argument(
        "--insecure-no-auth",
        action="store_true",
        help="Silence the warning about a non-loopback bind without AUTOXGB_API_TOKENS_FILE",
    )
    a = p.parse_args()
    main(a.transport, a.host, a.port, a.home, a.insecure_no_auth)


if __name__ == "__main__":
    cli()
