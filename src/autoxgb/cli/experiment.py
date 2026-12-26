"""``autoxgb experiment``: governed experiments from a shell.

Each command calls :class:`autoxgb.governance.GovernedExperiment`. With ``--json`` it
prints the object the matching governed MCP tool returns.
"""

import json
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

import typer

from autoxgb.cli._usage import _JsonUsageCommand

if TYPE_CHECKING:
    from autoxgb.governance import GovernedExperiment

app = typer.Typer(
    help="Governed experiments: a ledger, leakage checks and a sealed holdout",
    no_args_is_help=True,
)

_LEAKAGE = 3
_HOLDOUT = 4
_FIT_FAILED = 5
_EXIT_CODES = {
    "LEAKAGE_DETECTED": _LEAKAGE,
    "HOLDOUT_SEALED": _HOLDOUT,
    "HOLDOUT_ALREADY_UNSEALED": _HOLDOUT,
    "FIT_FAILED": _FIT_FAILED,
}
_HEADLINE_METRICS = ("roc_auc", "brier_score", "f1_score", "rmse", "mae", "r2_score")

_EXPERIMENT = typer.Argument(..., help="Experiment ID, from `start` or `list`")
_MODEL = typer.Argument(..., help="Model ID, from `fit` or `report`")
_JSON = typer.Option(False, "--json", help="Emit one JSON result to stdout")
_DROP = typer.Option([], "--drop", help="Column to leave out. Repeat for several")
_EVALUATION_ONLY = typer.Option(
    [], "--evaluation-only", help="Group column to keep out of training. Repeat for several"
)


class _ExperimentCommand(_JsonUsageCommand):
    failure = {"ok": False}


def _open(experiment_id: str) -> "GovernedExperiment":
    from autoxgb.governance import GovernedExperiment

    return GovernedExperiment(experiment_id)


def _run(
    json_output: bool, action: Callable[[], dict[str, Any]], show: Callable[[dict[str, Any]], str]
) -> None:
    """Print one result or refusal. The exit code is 0 only when ``ok`` is true."""
    from autoxgb.governance import GovernanceError
    from autoxgb.workspace import WorkspaceError, _jsonable

    try:
        with redirect_stdout(sys.stderr):
            result = action()
    except GovernanceError as exc:
        result = exc.to_dict()
    except WorkspaceError as exc:
        result = GovernanceError(str(exc), code="WORKSPACE_ERROR").to_dict()
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        result = GovernanceError(message, code="COMMAND_FAILED").to_dict()

    error = result.get("error")
    if json_output:
        typer.echo(json.dumps(_jsonable(result), allow_nan=False))
    elif error:
        typer.echo(f"{error['code']}: {error['message']}", err=True)
        for action_text in error["next_actions"]:
            typer.echo(f"- {action_text}", err=True)
    else:
        typer.echo(show(result))
    if error:
        raise typer.Exit(code=_EXIT_CODES.get(error["code"], 1))
    if not result["ok"]:  # Only a leakage report can say so without being an error.
        raise typer.Exit(code=_LEAKAGE)


def _pairs(option: str, items: list[str]) -> dict[str, str]:
    from autoxgb.governance import GovernanceError

    pairs: dict[str, str] = {}
    for item in items:
        column, _, value = item.partition("=")
        if not column or not value or column in pairs:
            raise GovernanceError(
                f"Invalid {option} {item!r}. Use COLUMN=VALUE once per column",
                code="INVALID_ARGUMENT",
            )
        pairs[column] = value
    return pairs


def _metrics(metrics: dict[str, Any] | None) -> str:
    return ", ".join(
        f"{name} {metrics[name]:.4f}"
        for name in _HEADLINE_METRICS
        if metrics and metrics.get(name) is not None
    )


def _findings(findings: list[dict[str, Any]]) -> str:
    return "\n".join(f"{f['severity']}: {f['message']} [{f['code']}]" for f in findings)


@app.command(cls=_ExperimentCommand)
def start(
    data_path: Path = typer.Argument(..., help="CSV or Parquet file"),
    target: str = typer.Argument(..., help="Target column"),
    time_column: Optional[str] = typer.Option(None, help="Column with each row's as-of time"),
    holdout_start: Optional[str] = typer.Option(
        None, help="Seal rows on or after this ISO date. Required with --time-column"
    ),
    holdout_end: Optional[str] = typer.Option(None, help="Last date in the sealed window"),
    id_column: List[str] = typer.Option([], help="Column to exclude from every fit. Repeatable"),
    entity_column: Optional[str] = typer.Option(None, help="Entity ID to compare across the seal"),
    entity_disjoint: bool = typer.Option(
        False, "--entity-disjoint", help="Block fits when entities appear on both sides"
    ),
    availability: List[str] = typer.Option(
        [], help="COLUMN=DURATION after the row's time, such as balance=P1M. Repeatable"
    ),
    name: Optional[str] = typer.Option(None, help="Name for the experiment"),
    json_output: bool = _JSON,
) -> None:
    """Declare an experiment and seal its out-of-time holdout."""

    def action() -> dict[str, Any]:
        from autoxgb.governance import GovernedExperiment

        exp = GovernedExperiment.start(
            data_path,
            target,
            time_column=time_column,
            holdout_start=holdout_start,
            holdout_end=holdout_end,
            id_columns=id_column,
            entity_column=entity_column,
            entity_disjoint=entity_disjoint,
            availability=_pairs("--availability", availability) or None,
            name=name,
        )
        return {"ok": True, **exp.spec}

    def show(spec: dict[str, Any]) -> str:
        sealed = f"{spec['holdout']['rows']} sealed" if spec["holdout"] else "no holdout"
        return f"{spec['experiment_id']}: {spec['development_rows']} development rows, {sealed}"

    _run(json_output, action, show)


@app.command("check-leakage", cls=_ExperimentCommand)
def check_leakage(
    experiment_id: str = _EXPERIMENT,
    drop: List[str] = _DROP,
    evaluation_only: List[str] = _EVALUATION_ONLY,
    json_output: bool = _JSON,
) -> None:
    """Check the development rows. Exits 3 if a finding would block a fit."""
    _run(
        json_output,
        lambda: _open(experiment_id).check_leakage(drop, evaluation_only).to_dict(),
        lambda report: _findings(report["findings"]) or "No findings",
    )


@app.command(cls=_ExperimentCommand)
def fit(
    experiment_id: str = _EXPERIMENT,
    n_trials: int = typer.Option(5, help="Optuna trials"),
    drop: List[str] = _DROP,
    acknowledge: List[str] = typer.Option(
        [], help="COLUMN=REASON for a leakage error you have checked. Repeatable"
    ),
    n_splits: int = typer.Option(5, help="Walk-forward folds"),
    gap: str = typer.Option("0", help="Rows or a duration such as 1D between train and test"),
    metric: Optional[str] = typer.Option(None, help="Metric to optimise"),
    evaluation_only: List[str] = _EVALUATION_ONLY,
    min_group_size: int = typer.Option(30, help="Smallest holdout group to report"),
    json_output: bool = _JSON,
) -> None:
    """Fit on development rows after a leakage check, and record the attempt."""

    def action() -> dict[str, Any]:
        options = {} if metric is None else {"metric": metric}
        return _open(experiment_id).fit(
            n_trials=n_trials,
            drop_columns=drop,
            acknowledged=_pairs("--acknowledge", acknowledge),
            evaluation_only_columns=evaluation_only or None,
            min_group_size=min_group_size,
            n_splits=n_splits,
            gap=int(gap) if gap.isdecimal() else gap,
            _structured_failures=True,
            **options,
        )

    def show(result: dict[str, Any]) -> str:
        warnings = _findings(result["leakage_warnings"])
        metrics = _metrics(result["metrics"]["development_validation"])
        line = f"fit {result['fit']}: {result['model_id']}, development {metrics}"
        return f"{warnings}\n{line}" if warnings else line

    _run(json_output, action, show)


@app.command(cls=_ExperimentCommand)
def report(experiment_id: str = _EXPERIMENT, json_output: bool = _JSON) -> None:
    """Show every fit, the counts and the state of the holdout."""

    def show(result: dict[str, Any]) -> str:
        counts, holdout = result["counts"], result["holdout"]
        lines = [
            f"{result['name']}: {counts['fits']} fits, {counts['fit_attempts']} attempts, "
            f"{counts['trials']} trials"
        ]
        for f in result["fits"]:
            metrics = _metrics(f["metrics"]["development_validation"])
            lines.append(f"fit {f['fit']}: {f['model_id']}, development {metrics}")
        if holdout and holdout["metrics"]:
            metrics = _metrics(holdout["metrics"])
            lines.append(f"holdout: unsealed for {holdout['unsealed_for']}, {metrics}")
        return "\n".join([*lines, *result["notes"]])

    _run(json_output, lambda: _open(experiment_id).report(), show)


@app.command(cls=_ExperimentCommand)
def unseal(
    experiment_id: str = _EXPERIMENT,
    model_id: str = _MODEL,
    reason: str = typer.Option(..., help="Why this model was chosen. Recorded in the ledger"),
    json_output: bool = _JSON,
) -> None:
    """Unseal the holdout, once, for the chosen model."""
    _run(
        json_output,
        lambda: _open(experiment_id).unseal(model_id, reason),
        lambda result: f"{model_id}: out-of-time {_metrics(result['metrics'])}",
    )


@app.command(cls=_ExperimentCommand)
def card(
    experiment_id: str = _EXPERIMENT,
    model_id: str = _MODEL,
    intended_use: List[str] = typer.Option([], help="Intended use. Repeatable"),
    limitation: List[str] = typer.Option([], help="Known limitation. Repeatable"),
    json_output: bool = _JSON,
) -> None:
    """Write the model card and inventory record, with a governance section."""
    _run(
        json_output,
        lambda: _open(experiment_id).model_card(model_id, intended_use or None, limitation or None),
        lambda result: f"{result['path']}\n{result['inventory_path']}",
    )


@app.command("list", cls=_ExperimentCommand)
def list_command(json_output: bool = _JSON) -> None:
    """List experiments, newest first."""

    def action() -> dict[str, Any]:
        from autoxgb.governance import list_experiments

        return {"ok": True, "experiments": list_experiments(include_status=True)}

    def show(result: dict[str, Any]) -> str:
        return (
            "\n".join(
                f"{e['experiment_id']}: {e['name']}, {e['fits']} fits, "
                f"holdout {e['holdout_state'] or 'none'}"
                for e in result["experiments"]
            )
            or "No experiments"
        )

    _run(json_output, action, show)
