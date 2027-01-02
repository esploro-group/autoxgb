"""Main CLI application for AutoXGBoost."""

import json
import os
import sys
from contextlib import redirect_stdout
from functools import wraps
from pathlib import Path
from typing import Any, Callable, List, NoReturn, Optional, ParamSpec

import typer
from rich.console import Console
from rich.panel import Panel

from autoxgb.cli._usage import _JsonUsageCommand
from autoxgb.cli.experiment import app as experiment_app

app = typer.Typer(
    name="autoxgb",
    help="Automated XGBoost training with governance and explainability",
    add_completion=False,
)
app.add_typer(experiment_app, name="experiment")

console = Console()


_P = ParamSpec("_P")


class _CommandError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _fail(json_output: bool, code: str, message: str) -> NoReturn:
    if json_output:
        raise _CommandError(code, message)
    raise typer.Exit(code=1)


def _load_dataframe(data_path: Path) -> Any:
    """Load a CSV or Parquet file, or return None for an unsupported suffix.

    The suffix check is case-insensitive so ``DATA.CSV`` and
    ``DATA.PARQUET`` are accepted like their lower-case forms.
    """
    import pandas as pd

    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(data_path)
    if suffix in [".parquet", ".pq"]:
        return pd.read_parquet(data_path)
    return None


def _json_command(
    command: Callable[_P, dict[str, Any] | None],
) -> Callable[_P, None]:
    """Keep a command's Typer signature and isolate diagnostics in JSON mode."""

    @wraps(command)
    def invoke(*args: _P.args, **kwargs: _P.kwargs) -> None:
        if not kwargs.get("json_output", False):
            command(*args, **kwargs)
            return
        try:
            with redirect_stdout(sys.stderr):
                result = command(*args, **kwargs)
                # Match the MCP Workspace's conversion of non-finite metrics to null.
                from autoxgb.workspace import _jsonable

                payload = json.dumps(_jsonable(result), allow_nan=False)
        except _CommandError as error:
            typer.echo(json.dumps({"error": {"code": error.code, "message": str(error)}}))
            raise typer.Exit(code=1) from error
        except Exception as error:
            typer.echo(json.dumps({"error": {"code": "command_failed", "message": str(error)}}))
            raise typer.Exit(code=1) from error
        typer.echo(payload)

    return invoke


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        from autoxgb import __version__

        console.print(f"AutoXGBoost version: {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None,
        "--version",
        "-v",
        help="Show version and exit",
        callback=version_callback,
        is_eager=True,
    ),
) -> None:
    """AutoXGBoost - Automated XGBoost training with governance and explainability."""
    pass


@app.command(cls=_JsonUsageCommand)
@_json_command
def train(
    data_path: Path = typer.Argument(..., help="Path to training data (CSV/Parquet)"),
    target: str = typer.Argument(..., help="Target column name"),
    task: str = typer.Option(
        "auto",
        help="Task type: 'classification', 'regression', or 'auto' for automatic detection",
    ),
    output_dir: Path = typer.Option(
        Path("./autoxgb_output"), "--output", "-o", help="Output directory for models and reports"
    ),
    test_size: float = typer.Option(0.2, help="Test set size (0.0-1.0)"),
    n_trials: int = typer.Option(100, help="Number of Optuna optimization trials"),
    pruning: bool = typer.Option(
        False, "--pruning", help="Prune weak trials across folds (requires --time-column)."
    ),
    n_jobs: Optional[int] = typer.Option(None, help="XGBoost threads per model."),
    device: Optional[str] = typer.Option(None, help="XGBoost device: cpu or cuda."),
    optuna_jobs: int = typer.Option(1, help="Number of concurrent Optuna trials."),
    early_stopping_rounds: Optional[int] = typer.Option(
        None, min=1, help="Patience for early stopping within walk-forward folds."
    ),
    time_column: Optional[str] = typer.Option(
        None,
        help="Column that orders rows in time. Enables time-based tuning and an "
        "out-of-time holdout of the most recent rows or periods.",
    ),
    n_splits: int = typer.Option(5, help="Tuning folds (with --time-column)"),
    cv: str = typer.Option("walk_forward", help="Time-based tuning: walk_forward or purged_kfold."),
    label_horizon: int = typer.Option(
        0, min=0, help="Purged k-fold label horizon in rows or observed periods."
    ),
    embargo: int = typer.Option(
        0, min=0, help="Additional units omitted after each test label window."
    ),
    gap: str = typer.Option(
        "0", help="Rows, periods or a duration such as 1D before walk-forward tests and the holdout"
    ),
    entity_column: Optional[str] = typer.Option(
        None, help="With --time-column, exclude test IDs from each training window."
    ),
    split_by: str = typer.Option(
        "row",
        help="Use 'row' or 'period' to count --test-size and integer --gap by row or distinct timestamp.",
    ),
    metric: Optional[str] = typer.Option(
        None,
        help="Metric to optimise: f1_score|roc_auc|accuracy|precision|recall|log_loss "
        "(classification), rmse|mae|mse|r2_score|r2|mape (regression)",
    ),
    evaluation_only: Optional[List[str]] = typer.Option(
        None,
        "--evaluation-only",
        help="Holdout grouping column excluded from training. Repeatable.",
    ),
    min_group_size: int = typer.Option(30, min=2, help="Minimum holdout rows per reported group."),
    monotone: Optional[List[str]] = typer.Option(
        None, "--monotone", help="Numeric FEATURE:+1 or FEATURE:-1. Repeat for each feature."
    ),
    random_seed: int = typer.Option(42, help="Random seed for reproducibility"),
    mlflow_experiment: Optional[str] = typer.Option(
        None, help="Log run to MLflow under the specified experiment name."
    ),
    mlflow_tracking_uri: Optional[str] = typer.Option(None, help="MLflow tracking URI."),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> dict[str, Any] | None:
    """
    Train an XGBoost model with automated preprocessing and hyperparameter optimization.

    Example:
        autoxgb train data.csv target_column --task classification --n-trials 50
    """
    from autoxgb import AutoXGBTrainer
    from autoxgb.training.trainer import split_evaluation_columns
    from autoxgb.validation.evaluator import ModelEvaluator

    console.print(
        Panel.fit(
            "[bold cyan]AutoXGBoost Training Pipeline[/bold cyan]",
            subtitle="Optuna · purged k-fold" if cv == "purged_kfold" else "Optuna · walk-forward",
        )
    )

    console.print(f"\n[green]✓[/green] Data path: {data_path}")
    console.print(f"[green]✓[/green] Target column: {target}")
    console.print(f"[green]✓[/green] Task type: {task}")
    console.print(f"[green]✓[/green] Output directory: {output_dir}")
    console.print(f"[green]✓[/green] Optimization trials: {n_trials}")

    if mlflow_tracking_uri and not mlflow_experiment:
        console.print("\n[red]✗[/red] Error: --mlflow-tracking-uri requires --mlflow-experiment")
        _fail(
            json_output,
            "mlflow_experiment_required",
            "--mlflow-tracking-uri requires --mlflow-experiment",
        )

    if mlflow_experiment:
        try:
            import mlflow
            from autoxgb.integrations.mlflow import log_to_mlflow
        except ImportError:
            console.print(
                "\n[red]✗[/red] MLflow is not installed. Install with 'uv sync --extra mlflow' or 'pip install mlflow-skinny'."
            )
            _fail(
                json_output,
                "mlflow_not_installed",
                "MLflow is not installed. Install with 'uv sync --extra mlflow' or 'pip install mlflow-skinny'.",
            )

    # Check file exists
    if not data_path.exists():
        console.print(f"\n[red]✗[/red] Error: Data file not found: {data_path}")
        _fail(json_output, "input_not_found", f"Data file not found: {data_path}")

    # Load data
    console.print("\n[yellow]⚙[/yellow]  Loading data...")
    try:
        df = _load_dataframe(data_path)
        if df is None:
            console.print(f"[red]✗[/red] Unsupported file format: {data_path.suffix}")
            console.print("[dim]Supported formats: .csv, .parquet[/dim]")
            _fail(
                json_output,
                "unsupported_input_format",
                f"Unsupported file format: {data_path.suffix}",
            )
    except _CommandError:
        raise
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading data: {e}")
        _fail(json_output, "input_read_failed", f"Error loading data: {e}")

    # Check target column exists
    if target not in df.columns:
        console.print(f"[red]✗[/red] Target column '{target}' not found in data")
        console.print(f"[dim]Available columns: {', '.join(df.columns)}[/dim]")
        _fail(json_output, "target_not_found", f"Target column {target!r} not found in data")

    console.print(f"[green]✓[/green] Loaded {len(df)} rows, {len(df.columns)} columns")

    try:
        df, groups = split_evaluation_columns(
            df, evaluation_only, target=target, time_column=time_column, entity_column=entity_column
        )
    except ValueError as e:
        typer.echo(str(e), err=True)
        _fail(json_output, "invalid_evaluation_columns", str(e))

    # Prepare features and target
    X = df.drop(columns=[target])
    y = df[target]

    if time_column is not None and time_column not in X.columns:
        console.print(
            f"✗ Time column {time_column!r} not found in features", style="red", markup=False
        )
        console.print(
            f"Available columns: {', '.join(map(str, X.columns))}", style="dim", markup=False
        )
        _fail(
            json_output,
            "time_column_not_found",
            f"Time column {time_column!r} not found in features",
        )

    constraints: dict[str, int] = {}
    for item in monotone or []:
        name, _, direction = item.rpartition(":")
        if not name or direction not in ("+1", "1", "-1") or name in constraints:
            message = f"Invalid --monotone {item!r}. Use FEATURE:+1 or FEATURE:-1 once per feature."
            console.print(message)
            _fail(json_output, "invalid_monotone_constraint", message)
        constraints[name] = int(direction)

    # Initialize trainer
    console.print(
        f"\n[yellow]⚙[/yellow]  Initializing trainer (task={task}, n_trials={n_trials})..."
    )
    trainer = AutoXGBTrainer(
        task=task,
        n_trials=n_trials,
        pruning=pruning,
        n_jobs=n_jobs,
        device=device,
        optuna_jobs=optuna_jobs,
        early_stopping_rounds=early_stopping_rounds,
        time_column=time_column,
        split_by=split_by,
        entity_column=entity_column,
        monotone_constraints=constraints or None,
        cv=cv,
        label_horizon=label_horizon,
        embargo=embargo,
        random_seed=random_seed,
        n_splits=n_splits,
        gap=int(gap) if gap.isdecimal() else gap,
        metric=metric,
    )

    # Train model
    console.print("\n[yellow]⚙[/yellow]  Training model with hyperparameter optimization...")
    console.print("[dim]This may take a few minutes...[/dim]")

    try:
        trainer.fit(
            X, y, test_size=test_size, evaluation_only=groups, min_group_size=min_group_size
        )
    except Exception as e:
        console.print(f"\n[red]✗[/red] Error during training: {e}")
        _fail(json_output, "training_failed", f"Error during training: {e}")

    console.print("\n[green]✓[/green] Training complete!")
    console.print(f"[dim]Detected task: {trainer.task}[/dim]")
    info = trainer.validation_summary()
    if "pruned_trials" in info:
        console.print(f"Pruned trials: {info['pruned_trials']}")
    if info.get("description"):
        console.print(f"[dim]Validation: {info['description']}[/dim]")

    wf = trainer.walk_forward_results
    if wf:
        from rich.table import Table

        from autoxgb.reporting.model_card import FOLD_TUNING_NOTE

        preferred = [trainer.optimisation_metric, "accuracy", "roc_auc", "log_loss", "rmse", "mae"]
        keys = [k for k in dict.fromkeys(preferred) if k is not None and k in wf["mean"]][:4]
        scheme = "Walk-forward folds"
        if info["strategy"] == "purged_kfold":
            scheme = f"Purged k-fold (label_horizon={label_horizon}, embargo={embargo})"
        table = Table(
            title=f"{scheme} (tuning metric: {trainer.optimisation_metric})",
            caption=FOLD_TUNING_NOTE,
        )
        table.add_column("fold", justify="right")
        table.add_column("train rows", justify="right")
        table.add_column("test window")
        for k in keys:
            table.add_column(k, justify="right")
        bounds = {f["fold"]: f for f in info.get("folds", [])}
        for f in wf["folds"]:
            b = bounds.get(f["fold"], {})
            window = f"{str(b.get('test_start', ''))[:10]} → {str(b.get('test_end', ''))[:10]}"
            table.add_row(
                str(f["fold"]),
                str(b.get("train_rows", "")),
                window,
                *[f"{f.get(k, float('nan')):.4f}" for k in keys],
            )
        table.add_section()
        table.add_row("mean", "", "", *[f"{wf['mean'][k]:.4f}" for k in keys], style="bold")
        table.add_row("sd", "", "", *[f"{wf['std'][k]:.4f}" for k in keys])
        console.print()
        console.print(table)

    # Print metrics
    if trainer.training_metrics:
        label = info.get("holdout_label", "holdout")
        console.print(f"\n[bold]📊 Metrics on {label}:[/bold]")
        for metric_name, value in trainer.training_metrics.items():
            if isinstance(value, float) and value.is_integer() and abs(value) >= 1:
                console.print(f"  {metric_name}: {int(value)}")
            elif isinstance(value, float):
                console.print(f"  {metric_name}: {value:.4f}")
            else:
                console.print(f"  {metric_name}: {value}")
        if info.get("holdout_period"):
            start, end = (str(x)[:10] for x in info["holdout_period"])
            console.print(f"[dim]  holdout period: {start} → {end}[/dim]")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = output_dir / "model.pkl"
    trainer.save(model_path)
    console.print(f"\n[green]✓[/green] Model saved to: {model_path}")

    if mlflow_experiment:
        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(mlflow_experiment)
        with mlflow.start_run(run_name=output_dir.name):
            card_path = output_dir / "model_card.md"
            card_text = card_path.read_text(encoding="utf-8") if card_path.exists() else None
            log_to_mlflow(trainer, input_example=X.head(5), model_card=card_text)
        console.print(f"[green]✓[/green] Logged run to MLflow experiment: {mlflow_experiment}")

    # Generate evaluation report
    report_path: Path | None = None
    if trainer.training_metrics:
        # A forecasting model is scored with regression metrics.
        evaluator = ModelEvaluator(
            task="classification" if trainer.task == "classification" else "regression"
        )
        evaluator.metrics = trainer.training_metrics
        report = evaluator.generate_report()

        if trainer.holdout_group_report_ is not None:
            report += "\n\n" + trainer.holdout_group_report_
        report_path = output_dir / "training_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        console.print(f"[green]✓[/green] Report saved to: {report_path}")

    console.print("\n[bold green]✨ Training pipeline completed successfully![/bold green]")

    if json_output:
        return {
            "task": trainer.task,
            "validation": info,
            "metrics": trainer.training_metrics,
            "walk_forward": wf,
            "walk_forward_role": "tuning" if wf else None,
            "model_path": str(model_path),
            "report_path": str(report_path) if report_path is not None else None,
        }
    return None


@app.command("verify-artefact")
def verify_artefact_command(
    directory: Path = typer.Argument(..., help="Saved model directory or model file"),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> None:
    """Verify saved evidence without loading a pickle or modifying files."""
    from autoxgb.artefact import verify_artefact

    problems = verify_artefact(directory)
    if json_output:
        typer.echo(json.dumps({"ok": not problems, "mismatches": problems}))
    elif problems:
        for problem in problems:
            typer.echo(problem, err=True)
    else:
        typer.echo("Artefact verified")
    if problems:
        raise typer.Exit(code=1)


@app.command(cls=_JsonUsageCommand)
@_json_command
def inventory(
    model_id: str = typer.Argument(..., help="Workspace model ID"),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> dict[str, Any] | None:
    """Show a workspace model's inventory and outstanding institution inputs."""
    from autoxgb.workspace import Workspace

    try:
        record = Workspace().inventory(model_id)
    except (OSError, ValueError, KeyError) as exc:
        if json_output:
            raise _CommandError("inventory_failed", str(exc)) from exc
        typer.echo(f"Cannot read model inventory: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if json_output:
        return record
    typer.echo(json.dumps(record, indent=2))
    return None


@app.command(cls=_JsonUsageCommand)
@_json_command
def compare(
    champion: str = typer.Argument(..., help="Workspace model ID or trusted .pkl file"),
    challenger: str = typer.Argument(..., help="Workspace model ID or trusted .pkl file"),
    data: Path = typer.Argument(..., help="Labelled holdout (CSV/Parquet)"),
    target: str = typer.Option(..., "--target", help="Outcome column"),
    time_column: Optional[str] = typer.Option(None, "--time-column", help="Recorded time column"),
    benchmark_train: Optional[Path] = typer.Option(
        None, "--benchmark-train", help="Earlier labelled data for a logistic benchmark"
    ),
    allow_unsigned: bool = typer.Option(
        False,
        "--allow-unsigned",
        help="Allow trusted legacy .pkl files without a signature.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> dict[str, Any] | None:
    """Compare two binary models on the same rows, with paired intervals."""
    from autoxgb import AutoXGBTrainer
    from autoxgb.governance.errors import GovernanceError
    from autoxgb.validation.comparison import Classifier, compare_models
    from autoxgb.workspace import Workspace, scoring_guard_for_file

    try:
        ws = Workspace()
        paths = [Path(name) for name in (champion, challenger)]
        files = [p.suffix.lower() == ".pkl" for p in paths]
        if all(files):
            frame = ws.load_data(data)
            model_paths = dict.fromkeys(p.resolve() for p in paths)
            records = [
                scoring_guard_for_file(p, frame, labelled=True, source="compare")
                for p in model_paths
            ]
            benchmark = ws.load_data(benchmark_train) if benchmark_train is not None else None
            if benchmark is not None:
                records.extend(
                    scoring_guard_for_file(
                        p, benchmark, labelled=True, source="compare_benchmark_train"
                    )
                    for p in model_paths
                )
            report = compare_models(
                Classifier(AutoXGBTrainer.load(paths[0], verify=not allow_unsigned)),
                Classifier(AutoXGBTrainer.load(paths[1], verify=not allow_unsigned)),
                frame,
                target=target,
                time_column=time_column,
                benchmark_train=benchmark,
            )
            for record in records:
                record()
        elif any(files):
            raise ValueError("Supply two workspace IDs or two .pkl files")
        else:
            report = ws.compare(
                champion,
                challenger,
                data,
                target=target,
                time_column=time_column,
                benchmark_train=benchmark_train,
            )
    except GovernanceError as exc:
        if json_output:
            raise _CommandError(exc.code, exc.message) from exc
        typer.echo(f"Cannot compare models: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except (OSError, ValueError, KeyError) as exc:
        if json_output:
            raise _CommandError("comparison_failed", str(exc)) from exc
        typer.echo(f"Cannot compare models: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if json_output:
        return report
    typer.echo(report["markdown"], nl=False)
    return None


@app.command(cls=_JsonUsageCommand)
@_json_command
def monitor(
    model: Path = typer.Argument(..., exists=True, dir_okay=False, help="Trained model (.pkl)"),
    data: Path = typer.Argument(
        ..., exists=True, dir_okay=False, help="Current data (CSV/Parquet)"
    ),
    allow_unsigned: bool = typer.Option(
        False, "--allow-unsigned", help="Allow a trusted legacy model without a signature."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> dict[str, Any] | None:
    """Print a stability report for a batch of unlabelled data."""
    from autoxgb import AutoXGBTrainer
    from autoxgb.governance.errors import GovernanceError
    from autoxgb.workspace import scoring_guard_for_file

    def fail(code: str, message: str) -> NoReturn:
        typer.echo(f"Cannot monitor model: {message}", err=True)
        _fail(json_output, code, message)

    try:
        frame = _load_dataframe(data)
        if frame is None:
            fail("unsupported_input_format", "Use a CSV or Parquet file for the current data")
        record = scoring_guard_for_file(model, frame, labelled=False, source="monitor")
        report = AutoXGBTrainer.load(model, verify=not allow_unsigned).monitor(frame)
        record()
    except GovernanceError as exc:
        fail(exc.code, exc.message)
    except (OSError, ValueError, KeyError) as exc:
        fail("monitoring_failed", str(exc))
    if json_output:
        return report
    typer.echo(report["markdown"], nl=False)
    return None


@app.command(cls=_JsonUsageCommand)
@_json_command
def validate(
    data_path: Path = typer.Argument(..., help="Path to validation data (CSV/Parquet)"),
    model_path: Path = typer.Argument(..., help="Path to trained model (.pkl)"),
    target: str = typer.Argument(..., help="Target column name"),
    output_dir: Path = typer.Option(
        Path("./validation_output"),
        "--output",
        "-o",
        help="Output directory for validation reports",
    ),
    allow_unsigned: bool = typer.Option(
        False, "--allow-unsigned", help="Allow a trusted legacy model without a signature."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> dict[str, Any] | None:
    """
    Validate a trained model on new data.

    Example:
        autoxgb validate test.csv model.pkl target_column --output ./reports
    """
    import pandas as pd
    from autoxgb import AutoXGBTrainer
    from autoxgb.governance.errors import GovernanceError
    from autoxgb.validation.evaluator import ModelEvaluator
    from autoxgb.workspace import scoring_guard_for_file

    console.print(Panel.fit("[bold cyan]Model Validation[/bold cyan]"))
    console.print(f"\n[green]✓[/green] Data: {data_path}")
    console.print(f"[green]✓[/green] Model: {model_path}")
    console.print(f"[green]✓[/green] Target: {target}")

    # Check files exist
    if not data_path.exists():
        console.print(f"\n[red]✗[/red] Data file not found: {data_path}")
        _fail(json_output, "input_not_found", f"Data file not found: {data_path}")

    if not model_path.exists():
        console.print(f"\n[red]✗[/red] Model file not found: {model_path}")
        _fail(json_output, "model_not_found", f"Model file not found: {model_path}")

    report_path = output_dir / "validation_report.txt"
    predictions_path = output_dir / "predictions.csv"
    inputs = (data_path.resolve(), model_path.resolve())
    for output_path in (report_path, predictions_path):
        if output_path.resolve() in inputs:
            console.print(f"\n[red]✗[/red] Output would overwrite an input file: {output_path}")
            _fail(
                json_output,
                "output_is_input",
                f"Output would overwrite an input file: {output_path}",
            )

    # Load data
    console.print("\n[yellow]⚙[/yellow]  Loading data...")
    try:
        df = _load_dataframe(data_path)
        if df is None:
            console.print(f"[red]✗[/red] Unsupported file format: {data_path.suffix}")
            _fail(
                json_output,
                "unsupported_input_format",
                f"Unsupported file format: {data_path.suffix}",
            )
    except _CommandError:
        raise
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading data: {e}")
        _fail(json_output, "input_read_failed", f"Error loading data: {e}")

    if target not in df.columns:
        console.print(f"[red]✗[/red] Target column '{target}' not found")
        _fail(json_output, "target_not_found", f"Target column {target!r} not found")

    console.print(f"[green]✓[/green] Loaded {len(df)} rows")

    # A governed workspace model keeps its out-of-time holdout sealed here too.
    try:
        record = scoring_guard_for_file(model_path, df, labelled=True, source="validate")
    except GovernanceError as e:
        console.print(f"[red]✗[/red] {e.message}")
        _fail(json_output, e.code, e.message)

    # Load model
    console.print("\n[yellow]⚙[/yellow]  Loading model...")
    try:
        trainer = AutoXGBTrainer.load(model_path, verify=not allow_unsigned)
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading model: {e}")
        _fail(json_output, "model_load_failed", f"Error loading model: {e}")

    console.print(f"[green]✓[/green] Model loaded (task: {trainer.task})")

    # Prepare data
    X = df.drop(columns=[target])
    y = df[target]

    # Make predictions
    console.print("\n[yellow]⚙[/yellow]  Generating predictions...")
    try:
        predictions = trainer.predict(X)
        # Get probabilities for classification
        probabilities = None
        if trainer.task == "classification":
            probabilities = trainer.predict_proba(X)
    except ValueError as e:
        console.print(f"[red]✗[/red] Error generating predictions: {e}")
        _fail(json_output, "prediction_failed", f"Error generating predictions: {e}")

    # Evaluate
    console.print("\n[yellow]⚙[/yellow]  Calculating metrics...")
    # A forecasting model is scored with regression metrics.
    evaluator = ModelEvaluator(
        task="classification" if trainer.task == "classification" else "regression"
    )
    metrics = evaluator.evaluate(y.values, predictions, probabilities, labels=trainer.classes_)
    if probabilities is not None and probabilities.shape[1] == 2:
        from autoxgb.validation.evaluator import alert_budget_metrics

        assert trainer.classes_ is not None
        metrics["classification_threshold"] = 0.5
        metrics.update(
            alert_budget_metrics((y == trainer.classes_[1]).to_numpy(), probabilities[:, 1])
        )
    record()

    # Print metrics
    console.print("\n[bold]📊 Validation Metrics:[/bold]")
    for metric_name, value in metrics.items():
        if isinstance(value, float) and not value.is_integer():
            console.print(f"  {metric_name}: {value:.4f}")
        else:
            console.print(f"  {metric_name}: {int(value) if isinstance(value, float) else value}")

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save report
    report = evaluator.generate_report()
    with open(report_path, "w") as f:
        f.write(report)
    console.print(f"\n[green]✓[/green] Report saved to: {report_path}")

    # Save predictions
    predictions_df = pd.DataFrame({"prediction": predictions})
    if probabilities is not None:
        for i in range(probabilities.shape[1]):
            predictions_df[f"probability_class_{i}"] = probabilities[:, i]

    predictions_df.to_csv(predictions_path, index=False)
    console.print(f"[green]✓[/green] Predictions saved to: {predictions_path}")

    console.print("\n[bold green]✨ Validation completed successfully![/bold green]")

    if json_output:
        return {
            "task": trainer.task,
            "metrics": metrics,
            "report_path": str(report_path),
            "predictions_path": str(predictions_path),
        }
    return None


@app.command(cls=_JsonUsageCommand)
@_json_command
def predict(
    model_path: Path = typer.Argument(..., help="Path to trained model (.pkl)"),
    data_path: Path = typer.Argument(..., help="Path to the rows to score (CSV/Parquet)"),
    id_cols: Optional[str] = typer.Option(
        None, "--id-cols", help="Comma-separated columns to copy next to each prediction"
    ),
    output: Path = typer.Option(
        Path("predictions.csv"), "--output", "-o", help="Predictions file (.csv or .parquet)"
    ),
    allow_unsigned: bool = typer.Option(
        False, "--allow-unsigned", help="Allow a trusted legacy model without a signature."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> dict[str, Any] | None:
    """
    Score new data with a trained model. No target column is needed.

    Example:
        autoxgb predict model.pkl today.parquet --id-cols timestamp,symbol -o preds.parquet
    """
    import pandas as pd
    from autoxgb import AutoXGBTrainer
    from autoxgb._model_files import model_checks
    from autoxgb.governance.errors import GovernanceError
    from autoxgb.workspace import (
        SUPPORTED_SUFFIXES,
        keyed_predictions,
        predict_with_probabilities,
        read_id_columns,
        scoring_guard_for_file,
    )

    def fail(code: str, message: str) -> NoReturn:
        console.print(f"[red]✗[/red] {message}")
        _fail(json_output, code, message)

    if not data_path.exists():
        fail("input_not_found", f"Data file not found: {data_path}")
    if not model_path.exists():
        fail("model_not_found", f"Model file not found: {model_path}")
    if data_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        fail("unsupported_input_format", f"Unsupported file format: {data_path.suffix}")
    if output.suffix.lower() not in SUPPORTED_SUFFIXES:
        fail("unsupported_output_format", f"Unsupported output format: {output.suffix}")
    if output.resolve() in (data_path.resolve(), model_path.resolve()):
        fail("output_is_input", f"Output would overwrite an input file: {output}")

    try:
        if data_path.suffix.lower() == ".csv":
            df = pd.read_csv(data_path)
        else:
            df = pd.read_parquet(data_path)
    except Exception as e:
        fail("input_read_failed", f"Error loading data: {e}")

    try:
        trainer = AutoXGBTrainer.load(model_path, verify=not allow_unsigned)
        model_sha256 = model_checks(model_path.read_bytes())[".sha256"].decode("ascii")
    except Exception as e:
        fail("model_load_failed", f"Error loading model: {e}")

    try:
        columns = [c.strip() for c in id_cols.split(",")] if id_cols else []
        ids = read_id_columns(df, columns, data_path)
        record = scoring_guard_for_file(model_path, df, labelled=False, source="predict")
        predictions, probabilities = predict_with_probabilities(trainer, df)
        scored = keyed_predictions(trainer, ids, predictions, probabilities)
    except GovernanceError as e:
        fail(e.code, e.message)
    except ValueError as e:
        fail("prediction_failed", f"Error generating predictions: {e}")
    scored["model_sha256"] = model_sha256
    record()

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".csv":
            scored.to_csv(output, index=False)
        else:
            scored.to_parquet(output, index=False)
    except Exception as e:
        fail("output_write_failed", f"Error writing predictions: {e}")
    console.print(f"[green]✓[/green] Scored {len(scored)} rows with model {model_sha256}")
    console.print(f"[green]✓[/green] Predictions saved to: {output}")

    if json_output:
        return {
            "rows": len(scored),
            "model_sha256": model_sha256,
            "predictions_path": str(output),
        }
    return None


@app.command()
def explain(
    model_path: Path = typer.Argument(..., help="Path to trained model (.pkl)"),
    data_path: Path = typer.Argument(..., help="Data for SHAP analysis (CSV/Parquet)"),
    output_dir: Path = typer.Option(
        Path("./explanations"), "--output", "-o", help="Output directory for SHAP reports"
    ),
    n_samples: int = typer.Option(100, min=1, help="Number of samples for SHAP analysis"),
    allow_unsigned: bool = typer.Option(
        False, "--allow-unsigned", help="Allow a trusted legacy model without a signature."
    ),
) -> None:
    """
    Generate SHAP explanations for a trained model.

    Example:
        autoxgb explain model.pkl test.csv --n-samples 500 --output ./shap_reports
    """
    from autoxgb import AutoXGBTrainer
    from autoxgb.explainability.shap_analyzer import SHAPAnalyzer
    from autoxgb.governance.errors import GovernanceError
    from autoxgb.workspace import scoring_guard_for_file

    console.print(Panel.fit("[bold cyan]Model Explainability (SHAP Analysis)[/bold cyan]"))
    console.print(f"\n[green]✓[/green] Model: {model_path}")
    console.print(f"[green]✓[/green] Data: {data_path}")
    console.print(f"[green]✓[/green] Samples: {n_samples}")

    # Check files exist
    if not model_path.exists():
        console.print(f"\n[red]✗[/red] Model file not found: {model_path}")
        raise typer.Exit(code=1)

    if not data_path.exists():
        console.print(f"\n[red]✗[/red] Data file not found: {data_path}")
        raise typer.Exit(code=1)

    # Load data
    console.print("\n[yellow]⚙[/yellow]  Loading data...")
    try:
        df = _load_dataframe(data_path)
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading data: {e}")
        raise typer.Exit(code=1)
    if df is None:
        console.print(f"[red]✗[/red] Unsupported file format: {data_path.suffix}")
        raise typer.Exit(code=1)

    console.print(f"[green]✓[/green] Loaded {len(df)} rows")

    # Load model
    console.print("\n[yellow]⚙[/yellow]  Loading model...")
    try:
        trainer = AutoXGBTrainer.load(model_path, verify=not allow_unsigned)
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading model: {e}")
        raise typer.Exit(code=1)

    console.print("[green]✓[/green] Model loaded")
    try:
        record = scoring_guard_for_file(model_path, df, labelled=False, source="explain")
    except GovernanceError as e:
        console.print(f"[red]✗[/red] {e.message}")
        raise typer.Exit(code=1)

    # Preprocess data
    console.print("\n[yellow]⚙[/yellow]  Preprocessing data...")
    assert trainer.preprocessor is not None  # restored by AutoXGBTrainer.load()
    try:
        X_encoded = trainer.preprocessor.transform(df)
    except ValueError as e:
        console.print(f"[red]✗[/red] Error preparing data: {e}")
        raise typer.Exit(code=1)

    # Sample if needed
    if len(X_encoded) > n_samples:
        X_sample = X_encoded.sample(n=n_samples, random_state=42)
        console.print(f"[dim]Sampled {n_samples} rows for SHAP analysis[/dim]")
    else:
        X_sample = X_encoded

    # Initialize SHAP analyzer
    console.print("\n[yellow]⚙[/yellow]  Initializing SHAP analyzer...")
    try:
        analyzer = SHAPAnalyzer(trainer.model)
        analyzer.fit(X_sample)
    except Exception as e:
        console.print(f"[red]✗[/red] Error initializing SHAP: {e}")
        console.print("[dim]Make sure SHAP is installed: pip install shap[/dim]")
        raise typer.Exit(code=1)

    # Calculate SHAP values
    console.print("\n[yellow]⚙[/yellow]  Calculating SHAP values...")
    console.print("[dim]This may take a few minutes...[/dim]")
    try:
        analyzer.explain(X_sample)
    except Exception as e:
        console.print(f"[red]✗[/red] Error calculating SHAP values: {e}")
        raise typer.Exit(code=1)
    record()

    # Get feature importance
    importance_df = analyzer.get_feature_importance()

    console.print("\n[bold]🎯 Top 10 Most Important Features:[/bold]")
    for idx, row in importance_df.head(10).iterrows():
        console.print(f"  {idx + 1}. {row['feature']}: {row['importance']:.6f}")  # type: ignore[operator]  # pandas-stubs: index label is Hashable (RangeIndex here)

    # Generate comprehensive report
    console.print("\n[yellow]⚙[/yellow]  Generating SHAP visualizations and reports...")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        file_paths = analyzer.generate_report(output_dir)

        console.print("\n[green]✓[/green] Reports generated:")
        for report_type, path in file_paths.items():
            console.print(f"  - {report_type}: {path}")

    except Exception as e:
        console.print(f"[yellow]⚠[/yellow]  Warning: Could not generate all visualizations: {e}")
        console.print("[dim]Some plots require matplotlib to be properly configured[/dim]")

    console.print("\n[bold green]✨ SHAP analysis completed successfully![/bold green]")


@app.command()
def reasons(
    model_path: Path = typer.Argument(..., help="Path to trained model (.pkl)"),
    data_path: Path = typer.Argument(..., help="Data to explain (CSV/Parquet)"),
    output: Path = typer.Option(
        Path("reasons.json"), "--output", "-o", help="Output path (.json or .csv)"
    ),
    max_reasons: int = typer.Option(
        4, "--max-reasons", min=1, help="Maximum adverse reasons per row"
    ),
    codes: Optional[Path] = typer.Option(
        None, "--codes", help="Optional YAML or CSV reason-code mapping table"
    ),
    n_samples: int = typer.Option(
        500, "--n-samples", min=1, help="Background sample size for SHAP"
    ),
    allow_unsigned: bool = typer.Option(
        False, "--allow-unsigned", help="Allow a trusted legacy model without a signature."
    ),
) -> None:
    """
    Compute principal adverse-action reasons per row from folded SHAP values.

    Example:
        autoxgb reasons model.pkl applicants.csv --codes reason_codes.yaml -o reasons.json
    """
    import csv
    import json

    from autoxgb import AutoXGBTrainer
    from autoxgb.explainability.reason_codes import compute_reason_codes
    from autoxgb.governance.errors import GovernanceError
    from autoxgb.workspace import scoring_guard_for_file

    if not model_path.exists():
        console.print(f"[red]✗[/red] Model file not found: {model_path}")
        raise typer.Exit(code=1)
    if not data_path.exists():
        console.print(f"[red]✗[/red] Data file not found: {data_path}")
        raise typer.Exit(code=1)
    if output.suffix.lower() not in (".json", ".csv"):
        console.print(
            f"[red]✗[/red] Unsupported output format: {output.suffix} (expected .json or .csv)"
        )
        raise typer.Exit(code=1)
    inputs = [data_path.resolve(), model_path.resolve()]
    if codes is not None:
        inputs.append(codes.resolve())
    if output.resolve() in inputs:
        console.print(f"[red]✗[/red] Output would overwrite an input file: {output}")
        raise typer.Exit(code=1)

    try:
        df = _load_dataframe(data_path)
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading data: {e}")
        raise typer.Exit(code=1)
    if df is None:
        console.print(f"[red]✗[/red] Unsupported file format: {data_path.suffix}")
        raise typer.Exit(code=1)

    try:
        trainer = AutoXGBTrainer.load(model_path, verify=not allow_unsigned)
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading model: {e}")
        raise typer.Exit(code=1)

    try:
        record = scoring_guard_for_file(model_path, df, labelled=False, source="reasons")
    except GovernanceError as e:
        console.print(f"[red]✗[/red] {e.message}")
        raise typer.Exit(code=1)

    try:
        result = compute_reason_codes(
            trainer,
            df,
            max_reasons=max_reasons,
            codes=codes,
            n_background=n_samples,
        )
    except Exception as e:
        console.print(f"[red]✗[/red] Error computing reason codes: {e}")
        raise typer.Exit(code=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".csv":
        fieldnames = ["row_index", "prediction", "probability", "codes_sha256"]
        for rank in range(1, max_reasons + 1):
            fieldnames.extend(
                [
                    f"reason_{rank}_code",
                    f"reason_{rank}_feature",
                    f"reason_{rank}_text",
                    f"reason_{rank}_contribution",
                ]
            )
        with open(output, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in result["rows"]:
                flat: dict[str, object] = {
                    "row_index": row["row_index"],
                    "prediction": row["prediction"],
                    "probability": row.get("probability", ""),
                    "codes_sha256": result["codes_sha256"] or "",
                }
                for r in row["reasons"]:
                    rank = r["rank"]
                    flat[f"reason_{rank}_code"] = r["code"]
                    flat[f"reason_{rank}_feature"] = r["feature"]
                    flat[f"reason_{rank}_text"] = r["text"]
                    flat[f"reason_{rank}_contribution"] = r["contribution"]
                writer.writerow(flat)
    else:
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    record()
    console.print(f"[green]✓[/green] Wrote reason codes for {result['n_rows']} rows to {output}")


@app.command()
def backup(
    out: Path = typer.Option(..., "--out", help="New .tar.gz archive"),
    data_dir: Path = typer.Option(Path("./data"), "--data-dir", "-d"),
) -> None:
    """Back up Studio while no jobs are writing datasets or models."""
    import sqlite3
    import tarfile

    from autoxgb._studio_data import backup_studio

    try:
        backup_studio(data_dir, out)
    except (OSError, sqlite3.Error, tarfile.TarError, ValueError) as exc:
        typer.echo(f"Backup failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Studio backup written to {out}")


@app.command()
def restore(
    archive: Path = typer.Argument(..., exists=True, dir_okay=False),
    data_dir: Path = typer.Option(..., "--data-dir", "-d", help="New Studio directory"),
) -> None:
    """Restore a trusted Studio backup into a new data directory."""
    import sqlite3
    import tarfile

    from autoxgb._studio_data import restore_studio

    try:
        restore_studio(archive, data_dir)
    except (OSError, sqlite3.Error, tarfile.TarError, ValueError) as exc:
        typer.echo(f"Restore failed: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Studio data restored to {data_dir}")


@app.command()
def serve(
    port: int = typer.Option(8000, "--port", "-p", help="Port to run the server on"),
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Host to bind the server to (use 0.0.0.0 to expose)"
    ),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development"),
    data_dir: Path = typer.Option(
        Path("./data"), "--data-dir", "-d", help="Directory for data storage"
    ),
    cors_origin: Optional[List[str]] = typer.Option(
        None,
        "--cors-origin",
        help=(
            "Browser origin allowed to call the API, e.g. http://localhost:5173. Repeat for "
            "several. Replaces the default (http://localhost:3000, http://127.0.0.1:3000). "
            "Also read from AUTOXGB_CORS_ORIGINS (comma-separated)."
        ),
    ),
    tokens_file: Optional[Path] = typer.Option(
        None,
        "--tokens-file",
        help=(
            "TOML file of hashed bearer tokens and scopes; turns authentication on. "
            "Also read from AUTOXGB_API_TOKENS_FILE. See `autoxgb hash-token`."
        ),
    ),
    insecure_no_auth: bool = typer.Option(
        False,
        "--insecure-no-auth",
        help="Silence the warning about binding to a non-loopback host without tokens.",
    ),
) -> None:
    """
    Start the AutoXGBoost API server for Studio UI.

    This server provides ML operations (training, prediction, analysis)
    for the Studio frontend. By default it has no authentication, so it binds
    to 127.0.0.1 and refuses browser requests from origins other than the
    Studio's (see --cors-origin). With --tokens-file every route except
    /health needs a bearer token with the right scope.

    Example:
        autoxgb serve --port 8000
        autoxgb serve --port 3001 --reload
        autoxgb serve --cors-origin http://localhost:5173
        autoxgb serve --host 0.0.0.0 --tokens-file tokens.toml
    """
    from autoxgb.utils.logger import json_logging

    if tokens_file is not None:
        os.environ["AUTOXGB_API_TOKENS_FILE"] = str(tokens_file)

    data_dir.mkdir(parents=True, exist_ok=True)
    if not json_logging():
        console.print(
            Panel.fit(
                "[bold cyan]AutoXGBoost API Server[/bold cyan]\n"
                "[dim]ML backend for Studio UI[/dim]",
                border_style="blue",
            )
        )

        console.print(f"\n[green]✓[/green] Host: {host}")
        console.print(f"[green]✓[/green] Port: {port}")
        console.print(f"[green]✓[/green] Data directory: {data_dir}")
        console.print(f"[green]✓[/green] Auto-reload: {reload}")
        if cors_origin:
            console.print(f"[green]✓[/green] Allowed browser origins: {', '.join(cors_origin)}")

        console.print(f"\n[yellow]🚀[/yellow]  Starting server at http://{host}:{port}")
        console.print("[dim]Press Ctrl+C to stop[/dim]")
        console.print(f"[dim]API docs available at http://{host}:{port}/docs[/dim]\n")

    try:
        from autoxgb.api.server import run_server

        run_server(
            host=host,
            port=port,
            reload=reload,
            data_dir=str(data_dir),
            cors_origins=cors_origin or None,
            insecure_no_auth=insecure_no_auth,
        )
    except ImportError as e:
        console.print(f"\n[red]✗[/red] Missing dependencies: {e}")
        console.print("[dim]Install with: pip install fastapi uvicorn[standard][/dim]")
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(f"\n[red]✗[/red] Server error: {e}")
        raise typer.Exit(code=1)


@app.command(cls=_JsonUsageCommand)
@_json_command
def forecast(
    data_path: Path = typer.Argument(..., help="Path to training data (CSV/Parquet)"),
    timestamp_col: str = typer.Argument(..., help="Timestamp column name"),
    target: str = typer.Argument(..., help="Target column name"),
    horizon: int = typer.Option(7, min=1, help="Forecast horizon (steps ahead)"),
    frequency: str = typer.Option(
        "D", help="Data frequency (D=daily, H=hourly, W=weekly, M=monthly)"
    ),
    steps: int = typer.Option(
        None, min=1, help="Number of steps to forecast (default: same as horizon)"
    ),
    output_dir: Path = typer.Option(Path("./forecasts"), help="Output directory for forecasts"),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON result to stdout"),
) -> dict[str, Any] | None:
    """Generate time-series forecasts with automatic lag/seasonal features.

    Example:
        autoxgb forecast sales.csv date sales --horizon 30 --frequency D
    """
    console.print(
        Panel.fit(
            "[bold]AutoXGBoost Temporal Forecasting[/bold]\n"
            "[dim]Lag, seasonal and calendar features[/dim]",
            border_style="blue",
        )
    )

    # Load data
    console.print(f"\n[yellow]📂[/yellow]  Loading data from {data_path}...")
    try:
        df = _load_dataframe(data_path)
        if df is None:
            console.print(f"[red]✗[/red] Unsupported file format: {data_path.suffix}")
            console.print("[dim]Supported formats: .csv, .parquet[/dim]")
            _fail(
                json_output,
                "unsupported_input_format",
                f"Unsupported file format: {data_path.suffix}",
            )
    except _CommandError:
        raise
    except Exception as e:
        console.print(f"[red]✗[/red] Error loading data: {e}")
        _fail(json_output, "input_read_failed", f"Error loading data: {e}")

    # Validate columns
    if timestamp_col not in df.columns:
        console.print(f"[red]✗[/red] Timestamp column '{timestamp_col}' not found")
        console.print(f"[dim]Available columns: {', '.join(df.columns)}[/dim]")
        _fail(json_output, "time_column_not_found", f"Timestamp column {timestamp_col!r} not found")

    if target not in df.columns:
        console.print(f"[red]✗[/red] Target column '{target}' not found")
        console.print(f"[dim]Available columns: {', '.join(df.columns)}[/dim]")
        _fail(json_output, "target_not_found", f"Target column {target!r} not found")

    console.print(f"[green]✓[/green] Loaded {len(df)} rows")

    # Initialize forecaster
    console.print("\n[yellow]⚙[/yellow]  Initializing temporal forecaster...")
    console.print(f"[dim]  Horizon: {horizon}, Frequency: {frequency}[/dim]")

    from autoxgb import AutoXGBTrainer
    import pandas as pd

    trainer = AutoXGBTrainer(task="forecasting")

    # Train
    console.print("\n[yellow]⚙[/yellow]  Training forecaster with temporal features...")
    console.print("[dim]This may take a few minutes...[/dim]")

    try:
        trainer.fit_temporal(
            data=df,
            timestamp_col=timestamp_col,
            target_col=target,
            horizon=horizon,
            frequency=frequency,
        )
    except Exception as e:
        console.print(f"\n[red]✗[/red] Error during training: {e}")
        _fail(json_output, "training_failed", f"Error during training: {e}")

    console.print("\n[green]✓[/green] Training complete!")

    wf = trainer.walk_forward_results
    if wf:
        from rich.table import Table

        keys = [k for k in ("mae", "rmse", "smape", "mase") if k in wf["mean"]]
        table = Table(title="Walk-forward fold metrics (out-of-sample estimates)")
        table.add_column("fold", justify="right")
        table.add_column("train rows", justify="right")
        table.add_column("test rows", justify="right")
        for k in keys:
            table.add_column(k, justify="right")
        for f in wf["folds"]:
            table.add_row(
                str(f["fold"]),
                str(f.get("train_rows", "")),
                str(f.get("test_rows", "")),
                *[f"{f.get(k, float('nan')):.4f}" for k in keys],
            )
        table.add_section()
        table.add_row("mean", "", "", *[f"{wf['mean'][k]:.4f}" for k in keys], style="bold")
        table.add_row("sd", "", "", *[f"{wf['std'][k]:.4f}" for k in keys])
        console.print()
        console.print(table)

    # Generate forecast
    forecast_steps = steps if steps is not None else horizon
    console.print(f"\n[yellow]📈[/yellow]  Generating {forecast_steps}-step forecast...")

    try:
        forecast = trainer.predict_temporal(steps=forecast_steps, return_intervals=True)
    except Exception as e:
        console.print(f"\n[red]✗[/red] Error generating forecast: {e}")
        _fail(json_output, "forecast_failed", f"Error generating forecast: {e}")

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    forecast_df = pd.DataFrame(
        {
            "step": range(1, forecast_steps + 1),
            timestamp_col: pd.to_datetime(forecast["timestamps"]),
            "forecast": forecast["point_forecast"],
            "lower_bound": forecast["lower_bound"],
            "upper_bound": forecast["upper_bound"],
        }
    )

    output_file = output_dir / "forecast.csv"
    forecast_df.to_csv(output_file, index=False)

    console.print(f"\n[green]✓[/green] Forecast saved to {output_file}")
    console.print("\n[bold]📊 Forecast Summary:[/bold]")
    console.print(f"  Mean forecast: {forecast['point_forecast'].mean():.2f}")
    console.print(f"  Min forecast:  {forecast['point_forecast'].min():.2f}")
    console.print(f"  Max forecast:  {forecast['point_forecast'].max():.2f}")

    console.print("\n[bold green]✨ Forecasting completed successfully![/bold green]")

    if json_output:
        return {
            "task": trainer.task,
            "horizon": horizon,
            "frequency": frequency,
            "steps": forecast_steps,
            "walk_forward": wf,
            "forecast_path": str(output_file),
            "summary": {
                "mean": forecast["point_forecast"].mean(),
                "min": forecast["point_forecast"].min(),
                "max": forecast["point_forecast"].max(),
            },
        }
    return None


@app.command()
def mcp(
    transport: str = typer.Option(
        "stdio", "--transport", "-t", help="stdio | streamable-http | sse"
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for HTTP transports"),
    port: int = typer.Option(8765, "--port", "-p", help="Port for HTTP transports"),
    home: Optional[Path] = typer.Option(
        None, "--home", help="Workspace directory (default: $AUTOXGB_HOME or ~/.autoxgb)"
    ),
    tokens_file: Optional[Path] = typer.Option(
        None,
        "--tokens-file",
        help=(
            "TOML file of hashed bearer tokens and scopes for HTTP transports; turns authentication on. "
            "Also read from AUTOXGB_API_TOKENS_FILE. See `autoxgb hash-token`."
        ),
    ),
    insecure_no_auth: bool = typer.Option(
        False,
        "--insecure-no-auth",
        help="Silence the warning about binding to a non-loopback host without tokens.",
    ),
) -> None:
    """
    Run the AutoXGBoost MCP server (for Claude, Cursor, VS Code, agent SDKs).

    Example:
        autoxgb mcp
        autoxgb mcp --transport streamable-http --port 8765
        autoxgb mcp --transport streamable-http --tokens-file tokens.toml
    """
    from autoxgb.mcp_server import main as mcp_main

    if tokens_file is not None:
        os.environ["AUTOXGB_API_TOKENS_FILE"] = str(tokens_file)
    mcp_main(
        transport=transport,
        host=host,
        port=port,
        home=str(home) if home else None,
        insecure_no_auth=insecure_no_auth,
    )


@app.command("hash-token")
def hash_token_command(
    name: str = typer.Option("studio", "--name", help="Name recorded with the token."),
    scope: List[str] = typer.Option(
        ["read"], "--scope", help="read, train or admin. Repeat for several."
    ),
) -> None:
    """
    Create a random bearer token and print it with a [[tokens]] entry for the tokens file.

    The token is shown once; only its SHA-256 hash goes in the file.

    Example:
        autoxgb hash-token --name alice --scope train >> tokens.toml
    """
    import secrets

    from autoxgb.api.auth import SCOPES, hash_token

    clean_name = name.strip()
    if not clean_name:
        console.print("[red]--name must not be empty[/red]")
        raise typer.Exit(code=2)
    bad = [s for s in scope if s not in SCOPES]
    if bad:
        console.print(f"[red]Unknown scope {bad[0]!r}; use {', '.join(SCOPES)}[/red]")
        raise typer.Exit(code=2)
    token = secrets.token_urlsafe(32)
    scopes = ", ".join(f'"{s}"' for s in scope)
    typer.echo(f"# token (keep it secret, shown once): {token}", err=True)
    typer.echo(
        f'[[tokens]]\nname = {json.dumps(clean_name)}\nsha256 = "{hash_token(token)}"\nscopes = [{scopes}]'
    )


if __name__ == "__main__":
    app()
