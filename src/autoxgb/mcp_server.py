"""AutoXGBoost MCP server.

Exposes the AutoXGBoost workspace to MCP clients (Claude Code, Claude Desktop,
Cursor, VS Code, OpenAI Agents SDK, LangChain, ...).

Run::

    autoxgb mcp                                   # stdio (default)
    autoxgb mcp --transport streamable-http --port 8765

Training is long-running, so ``train_model`` returns a ``job_id`` straight away
(or waits up to ``wait_seconds``); poll ``get_job`` for progress. Jobs run in a
small thread pool inside the server process.

Environment:
    AUTOXGB_HOME          workspace directory (default ``~/.autoxgb``)
    AUTOXGB_ALLOWED_DIRS  optional ``os.pathsep``-separated allowlist of data dirs
    AUTOXGB_MCP_WORKERS   concurrent training jobs (default 1)
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import wraps
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from mcp.types import ToolAnnotations
from pydantic import StrictInt

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _ServerClass

    MCP_V2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _ServerClass

    MCP_V2 = False

from autoxgb import __version__
from autoxgb.utils.logger import request_id, setup_logger
from autoxgb.workspace import Workspace, WorkspaceError, list_templates

INSTRUCTIONS = """\
AutoXGBoost trains, explains and documents XGBoost models on tabular files (CSV/Parquet).
Typical flow: profile_dataset -> train_model (returns job_id) -> get_job until status is
'completed' -> get_model / explain_model / generate_model_card / predict.
For time-ordered data (prices, factor panels, loan vintages, transactions) ALWAYS pass
time_column so validation is walk-forward with an out-of-time holdout instead of a
random split, which would leak future information. Metrics are estimates on held-out
data, not guarantees; never present model output as investment advice.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)


@dataclass
class Job:
    job_id: str
    params: dict[str, Any]
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    created_at: str = field(default_factory=lambda: _now())
    started_at: str | None = None
    finished_at: str | None = None
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None

    def view(self) -> dict[str, Any]:
        d = asdict(self)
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


class JobManager:
    def __init__(self, workspace: Workspace, max_workers: int = 1) -> None:
        self.workspace = workspace
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="autoxgb-job")

    def submit(self, params: dict[str, Any]) -> Job:
        job = Job(job_id=uuid.uuid4().hex[:12], params=params)
        with self._lock:
            self.jobs[job.job_id] = job
        logger.info("Training queued", extra={"job_id": job.job_id})
        self._pool.submit(copy_context().run, self._run, job)
        return job

    def _run(self, job: Job) -> None:
        job.status = "running"
        job.started_at = _now()
        logger.info("Training running", extra={"job_id": job.job_id})

        def on_progress(p: dict[str, Any]) -> None:
            job.progress = p

        try:
            job.result = self.workspace.train(**job.params, progress_callback=on_progress)
            job.status = "completed"
        except Exception as exc:  # surfaced to the client via get_job
            job.error = f"{type(exc).__name__}: {exc}"
            job.status = "failed"
        finally:
            job.finished_at = _now()
            logger.info("Training %s", job.status, extra={"job_id": job.job_id})

    def get(self, job_id: str) -> Job:
        try:
            return self.jobs[job_id]
        except KeyError:
            raise WorkspaceError(f"Unknown job id: {job_id!r}") from None

    def wait(self, job: Job, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while job.status in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.2)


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
        with their required/optional feature names. Pass a template name to train_model
        to apply its feature engineering."""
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
    ) -> dict[str, Any]:
        """Start training an XGBoost model with Optuna hyperparameter search.

        Returns a job_id immediately; poll get_job(job_id). Set wait_seconds (max 300)
        to block until done for small datasets.

        - time_column: column ordering rows in time. Enables walk-forward validation:
          expanding-window folds (n_splits) and a final out-of-time holdout.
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
            jobs.wait(job, min(float(wait_seconds), 300.0))
        return job.view()

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def get_job(job_id: str) -> dict[str, Any]:
        """Status of a training job: queued | running | completed | failed, Optuna
        progress (trial / n_trials / best_value), and on completion the model_id,
        holdout metrics, walk-forward fold summary and top SHAP features."""
        return jobs.get(job_id).view()

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def list_jobs() -> list[dict[str, Any]]:
        """List training jobs started by this server process (most recent first)."""
        return [
            {k: j.view()[k] for k in ("job_id", "status", "created_at", "finished_at", "progress")}
            | {"model_id": (j.result or {}).get("model_id"), "error": j.error}
            for j in sorted(jobs.jobs.values(), key=lambda j: j.created_at, reverse=True)
        ]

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
        fold boundaries), holdout metrics, per-fold walk-forward metrics, best
        hyperparameters, SHAP importance and input columns."""
        return ws.get_model(model_id)

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def inventory(model_id: str) -> dict[str, Any]:
        """Return saved model evidence and fields requiring institution input."""
        return ws.inventory(model_id)

    @mcp.tool(annotations=READ_ONLY)
    @_log_tool
    def predict(
        model_id: str,
        path: str | None = None,
        records: list[dict[str, Any]] | None = None,
        max_rows: int = 100,
    ) -> dict[str, Any]:
        """Predict with a trained model. Give either a CSV/Parquet path or inline
        records (list of {column: value}). Classification also returns class
        probabilities. At most max_rows predictions are returned."""
        return ws.predict(model_id, data_path=path, records=records, max_rows=max_rows)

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
        Optionally fit a logistic benchmark on a separate earlier file."""
        return ws.compare(
            champion,
            challenger,
            path,
            target=target,
            time_column=time_column,
            benchmark_train=benchmark_train,
        )

    @mcp.tool(annotations=WRITES)
    @_log_tool
    def check_stability(model_id: str, path: str) -> dict[str, Any]:
        """Compare score and numeric feature distributions with the training sample.
        Save the latest PSI for inventory and return PSI values and a Markdown report.
        No outcome column is required."""
        return ws.monitor(model_id, path)

    @mcp.tool(annotations=READ_ONLY)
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

    proto_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    proto_out = anyio.wrap_file(
        io.TextIOWrapper(
            os.fdopen(proto_fd, "wb", buffering=0), encoding="utf-8", write_through=True
        )
    )

    async def _serve() -> None:
        async with stdio_server(stdout=proto_out) as (read_stream, write_stream):
            server = _lowlevel(mcp)
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(_serve)


def main(
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    home: str | None = None,
) -> None:
    os.environ.setdefault("AUTOXGB_PROGRESS_BAR", "0")
    ws = Workspace(home) if home else Workspace()
    mcp = create_server(ws, host=host, port=port)
    logger.info("Starting MCP server %s over %s", __version__, transport)
    if transport == "stdio":
        _run_stdio(mcp)
    elif transport in ("streamable-http", "http", "sse"):
        kind = "sse" if transport == "sse" else "streamable-http"
        if MCP_V2:
            mcp.run(kind, host=host, port=port)
        else:
            mcp.run(transport=kind)
    else:
        raise SystemExit(f"Unknown transport {transport!r}")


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
    a = p.parse_args()
    main(a.transport, a.host, a.port, a.home)


if __name__ == "__main__":
    cli()
