"""
FastAPI server for AutoXGBoost Studio.

This module provides the API server that handles ML operations
for the Studio UI frontend.

Usage:
    autoxgb serve --port 8000
"""

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    WebSocket,
    WebSocketDisconnect,
    APIRouter,
    BackgroundTasks,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any, List, Literal, Set
import pandas as pd
import json
import os
import shutil
import uuid
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import threading

# AutoXGBoost imports
from autoxgb import AutoXGBTrainer
from autoxgb._model_files import SIDECARS
from autoxgb._studio_data import DATABASE, MIGRATIONS, migrate
from autoxgb.validation.splitter import parse_gap
from autoxgb.assistant import ConversationalAssistant, SuggestionsEngine
from autoxgb.pipelines import PipelineEngine, PipelineTemplates
from autoxgb.api.observability import Metrics, RequestLog, server_error
from autoxgb.utils.logger import JsonFormatter, json_logging, setup_logger
from autoxgb.api.security import (
    ALLOWED_HOSTS_ENV,
    CORS_ORIGINS_ENV,
    DEFAULT_CORS_ORIGINS,
    LocalOriginGuard,
    allowed_hosts_from_env,
    cors_origins_from_env,
    is_loopback_host,
    validate_origins,
)


def create_app(
    data_dir: str = "./data",
    cors_origins: Optional[List[str]] = None,
    allowed_hosts: Optional[List[str]] = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        data_dir: Where datasets, models and the SQLite database are stored.
        cors_origins: Browser origins allowed to call the API, for example
            ``["http://localhost:3000"]``. Defaults to the Studio's Vite dev server
            (``DEFAULT_CORS_ORIGINS``). A wildcard is refused. Requests from any other
            origin get ``403``; requests without an ``Origin`` header are unaffected.
        allowed_hosts: Host names accepted in the ``Host`` header (DNS-rebinding
            protection). ``None`` disables the check. ``get_app()`` passes the
            loopback names unless ``AUTOXGB_ALLOWED_HOSTS`` says otherwise.
    """

    app = FastAPI(
        title="AutoXGBoost API", description="ML API for AutoXGBoost Studio", version="1.0.0"
    )

    # Cross-origin policy. The API has no authentication, so only the Studio's own
    # origins may call it from a browser (see autoxgb/api/security.py).
    origins = validate_origins(DEFAULT_CORS_ORIGINS if cors_origins is None else cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["*"],
    )
    # Refuse other origins and foreign Host headers
    # before CORS handling or any route.
    app.add_middleware(LocalOriginGuard, allowed_origins=origins, allowed_hosts=allowed_hosts)

    logger = setup_logger("autoxgb.studio", stderr=True)
    metrics = None
    if os.environ.get("AUTOXGB_METRICS") == "1":
        try:
            metrics = Metrics(app)
        except ModuleNotFoundError as exc:
            if exc.name != "prometheus_client":
                raise
            raise RuntimeError("Install autoxgboost[observability] to enable metrics") from exc
    app.add_middleware(RequestLog, logger=logger, metrics=metrics)
    app.add_exception_handler(Exception, server_error)

    # Storage paths
    data_path = Path(data_dir).resolve()
    models_dir = data_path / "models"
    datasets_dir = data_path / "datasets"
    db_path = data_path / DATABASE

    data_path.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as db:
        migrate(db, data_path)
    models_dir.mkdir(exist_ok=True)
    datasets_dir.mkdir(exist_ok=True)

    def get_db():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        return conn

    # WebSocket connections for real-time updates
    active_connections: Set[WebSocket] = set()
    connections_lock = threading.Lock()

    async def broadcast_message(message: Dict[str, Any]):
        """Broadcast message to all WebSocket clients."""
        with connections_lock:
            disconnected = set()
            for ws in active_connections:
                try:
                    await ws.send_json(message)
                except Exception:
                    disconnected.add(ws)
            active_connections.difference_update(disconnected)

    # API Router with /api prefix
    api = APIRouter(prefix="/api")

    # ============================================================
    # Request/Response Models
    # ============================================================

    class TrainRequest(BaseModel):
        dataset_id: int
        name: str = "Experiment"
        target_column: str
        task: Optional[str] = "auto"
        timestamp_column: Optional[str] = None
        split_by: Literal["row", "period"] = "row"
        entity_column: Optional[str] = None
        gap: int | str = 0
        n_trials: int = 50
        test_size: float = 0.2
        horizon: Optional[int] = 30
        frequency: Optional[str] = "D"

    class ChatRequest(BaseModel):
        message: str
        context: Dict[str, Any] = {}

    class PredictRequest(BaseModel):
        data: List[Dict[str, Any]]

    class ActiveRequest(BaseModel):
        isActive: bool = True

    # ============================================================
    # Dashboard
    # ============================================================

    @api.get("/dashboard")
    async def get_dashboard():
        """Get dashboard statistics."""
        conn = get_db()
        c = conn.cursor()

        datasets_count = c.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
        experiments_count = c.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        models_count = c.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        completed_count = c.execute(
            "SELECT COUNT(*) FROM experiments WHERE status = 'completed'"
        ).fetchone()[0]

        recent_experiments = c.execute(
            """
            SELECT id, name, status, progress, created_at
            FROM experiments ORDER BY created_at DESC LIMIT 5
        """
        ).fetchall()

        conn.close()

        return {
            "datasets": datasets_count,
            "experiments": experiments_count,
            "models": models_count,
            "completed": completed_count,
            "recentExperiments": [dict(row) for row in recent_experiments],
        }

    # ============================================================
    # Datasets
    # ============================================================

    @api.get("/datasets")
    async def list_datasets():
        """List all datasets."""
        conn = get_db()
        c = conn.cursor()
        rows = c.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        conn.close()

        datasets = []
        for row in rows:
            d = dict(row)
            d["columnNames"] = json.loads(d["column_names"]) if d["column_names"] else []
            d["columnTypes"] = json.loads(d["column_types"]) if d["column_types"] else {}
            d["fileSize"] = d["file_size"]
            d["uploadedAt"] = d["created_at"]
            datasets.append(d)

        return datasets

    @api.get("/datasets/{dataset_id}")
    async def get_dataset(dataset_id: int):
        """Get dataset by ID with preview."""
        conn = get_db()
        c = conn.cursor()
        row = c.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Dataset not found")

        d = dict(row)
        d["columnNames"] = json.loads(d["column_names"]) if d["column_names"] else []
        d["columnTypes"] = json.loads(d["column_types"]) if d["column_types"] else {}

        # Load preview
        try:
            filepath = data_path / d["filepath"]
            if filepath.exists():
                df = pd.read_csv(filepath, nrows=100)
                d["preview"] = df.to_dict(orient="records")
                d["stats"] = df.describe().to_dict()
        except Exception:
            d["preview"] = []
            d["stats"] = {}

        return d

    @api.post("/datasets")
    async def upload_dataset(
        file: UploadFile = File(...), name: Optional[str] = None, description: str = ""
    ):
        """Upload a new dataset."""
        if not file.filename or not file.filename.endswith((".csv", ".parquet")):
            raise HTTPException(status_code=400, detail="Only CSV and Parquet files are supported")

        # Generate unique filename
        ext = Path(file.filename).suffix
        unique_name = f"{uuid.uuid4()}{ext}"
        filepath = datasets_dir / unique_name

        # Save file
        with open(filepath, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Load and analyze
        try:
            if ext == ".csv":
                df = pd.read_csv(filepath)
            else:
                df = pd.read_parquet(filepath)

            rows = len(df)
            columns = len(df.columns)
            column_names = df.columns.tolist()
            column_types = {col: str(dtype) for col, dtype in df.dtypes.items()}
            file_size = filepath.stat().st_size

        except Exception as e:
            filepath.unlink()
            raise HTTPException(status_code=400, detail=f"Failed to read file: {e}")

        # Save to database
        conn = get_db()
        c = conn.cursor()
        c.execute(
            """
            INSERT INTO datasets (name, filename, filepath, rows, columns, file_size, column_names, column_types, description)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                name or file.filename,
                file.filename,
                filepath.relative_to(data_path).as_posix(),
                rows,
                columns,
                file_size,
                json.dumps(column_names),
                json.dumps(column_types),
                description,
            ),
        )
        dataset_id = c.lastrowid
        conn.commit()
        conn.close()

        return {
            "id": dataset_id,
            "name": name or file.filename,
            "rows": rows,
            "columns": columns,
            "fileSize": file_size,
            "columnNames": column_names,
            "columnTypes": column_types,
        }

    @api.delete("/datasets/{dataset_id}")
    async def delete_dataset(dataset_id: int):
        """Delete a dataset."""
        conn = get_db()
        c = conn.cursor()
        row = c.execute("SELECT filepath FROM datasets WHERE id = ?", (dataset_id,)).fetchone()

        if not row:
            conn.close()
            raise HTTPException(status_code=404, detail="Dataset not found")

        # Delete file
        filepath = data_path / row["filepath"]
        if filepath.exists():
            filepath.unlink()

        # Delete from database
        c.execute("DELETE FROM suggestions WHERE dataset_id = ?", (dataset_id,))
        c.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        conn.commit()
        conn.close()

        return {"status": "deleted", "id": dataset_id}

    @api.post("/datasets/{dataset_id}/analyze")
    async def analyze_dataset(dataset_id: int, background_tasks: BackgroundTasks):
        """Analyze dataset and generate suggestions."""
        conn = get_db()
        c = conn.cursor()
        row = c.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Dataset not found")

        filepath = data_path / row["filepath"]
        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Dataset file not found")

        # Load data
        df = pd.read_csv(filepath) if filepath.suffix == ".csv" else pd.read_parquet(filepath)

        # Analyze with suggestions engine
        engine = SuggestionsEngine()
        suggestions = engine.analyze(df)

        # Save suggestions to database
        conn = get_db()
        c = conn.cursor()
        c.execute("DELETE FROM suggestions WHERE dataset_id = ?", (dataset_id,))

        for s in suggestions:
            # Convert enum values to strings for SQLite
            category = (
                s.type.value if hasattr(s, "type") and hasattr(s.type, "value") else "general"
            )
            priority = (
                s.priority.value
                if hasattr(s, "priority") and hasattr(s.priority, "value")
                else "medium"
            )
            title = s.title if hasattr(s, "title") else str(s)
            description = s.description if hasattr(s, "description") else ""
            action = str(s.action) if hasattr(s, "action") and s.action else ""

            c.execute(
                """
                INSERT INTO suggestions (dataset_id, category, priority, title, description, action)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (
                    dataset_id,
                    category,
                    priority,
                    title,
                    description,
                    action,
                ),
            )

        conn.commit()
        conn.close()

        return {
            "dataset_id": dataset_id,
            "suggestions": [
                {
                    "category": (
                        s.type.value
                        if hasattr(s, "type") and hasattr(s.type, "value")
                        else "general"
                    ),
                    "priority": (
                        s.priority.value
                        if hasattr(s, "priority") and hasattr(s.priority, "value")
                        else "medium"
                    ),
                    "title": s.title if hasattr(s, "title") else str(s),
                    "description": s.description if hasattr(s, "description") else "",
                    "impact": s.impact if hasattr(s, "impact") else "",
                }
                for s in suggestions
            ],
        }

    @api.get("/datasets/{dataset_id}/suggestions")
    async def get_dataset_suggestions(dataset_id: int):
        """Get suggestions for a dataset."""
        conn = get_db()
        c = conn.cursor()
        rows = c.execute("SELECT * FROM suggestions WHERE dataset_id = ?", (dataset_id,)).fetchall()
        conn.close()

        return [dict(row) for row in rows]

    # ============================================================
    # Experiments / Training
    # ============================================================

    @api.get("/experiments")
    async def list_experiments():
        """List all experiments."""
        conn = get_db()
        c = conn.cursor()
        rows = c.execute(
            """
            SELECT e.*, d.name as dataset_name
            FROM experiments e
            LEFT JOIN datasets d ON e.dataset_id = d.id
            ORDER BY e.created_at DESC
        """
        ).fetchall()
        conn.close()

        experiments = []
        for row in rows:
            e = dict(row)
            e["config"] = json.loads(e["config"]) if e["config"] else {}
            e["metrics"] = json.loads(e["metrics"]) if e["metrics"] else {}
            e["featureImportance"] = (
                json.loads(e["feature_importance"]) if e["feature_importance"] else []
            )
            e["datasetName"] = e.get("dataset_name", "Unknown")
            e["targetColumn"] = e.get("target_column", "")
            e["createdAt"] = e.get("created_at", "")
            e["completedAt"] = e.get("completed_at")
            e["modelPath"] = e.get("model_path")
            experiments.append(e)

        return experiments

    @api.get("/experiments/{experiment_id}")
    async def get_experiment(experiment_id: int):
        """Get experiment by ID."""
        conn = get_db()
        c = conn.cursor()
        row = c.execute(
            """
            SELECT e.*, d.name as dataset_name, d.filepath as dataset_path
            FROM experiments e
            LEFT JOIN datasets d ON e.dataset_id = d.id
            WHERE e.id = ?
        """,
            (experiment_id,),
        ).fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Experiment not found")

        e = dict(row)
        e["config"] = json.loads(e["config"]) if e["config"] else {}
        e["metrics"] = json.loads(e["metrics"]) if e["metrics"] else {}
        e["featureImportance"] = (
            json.loads(e["feature_importance"]) if e["feature_importance"] else []
        )

        return e

    @api.post("/experiments")
    async def create_experiment(request: TrainRequest, background_tasks: BackgroundTasks):
        """Create and start a new experiment."""
        try:
            _, duration = parse_gap(request.gap)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if duration is not None and not request.timestamp_column:
            raise HTTPException(
                status_code=422, detail="A duration gap requires a timestamp_column"
            )
        if request.entity_column is not None and (
            not request.timestamp_column
            or request.entity_column in (request.timestamp_column, request.target_column)
        ):
            raise HTTPException(
                status_code=422, detail="Choose distinct timestamp, entity and target columns"
            )
        if request.split_by == "period" and not request.timestamp_column:
            raise HTTPException(status_code=422, detail="Period splits require a timestamp_column")

        # Get dataset
        conn = get_db()
        c = conn.cursor()
        dataset = c.execute("SELECT * FROM datasets WHERE id = ?", (request.dataset_id,)).fetchone()

        if not dataset:
            conn.close()
            raise HTTPException(status_code=404, detail="Dataset not found")

        # Create experiment record
        config = {
            "n_trials": request.n_trials,
            "test_size": request.test_size,
            "timestamp_column": request.timestamp_column,
            "split_by": request.split_by,
            "entity_column": request.entity_column,
            "gap": request.gap,
            "horizon": request.horizon,
            "frequency": request.frequency,
        }

        c.execute(
            """
            INSERT INTO experiments (name, dataset_id, target_column, task, status, config)
            VALUES (?, ?, ?, ?, 'running', ?)
        """,
            (
                request.name,
                request.dataset_id,
                request.target_column,
                request.task,
                json.dumps(config),
            ),
        )
        experiment_id = c.lastrowid
        conn.commit()
        conn.close()

        # Run training in background thread
        def run_training():
            train_experiment_sync(
                experiment_id,
                dataset["filepath"],
                request.target_column,
                request.task,
                request.n_trials,
                request.test_size,
                get_db,
                models_dir,
                time_column=request.timestamp_column,
                split_by=request.split_by,
                entity_column=request.entity_column,
                gap=request.gap,
            )

        background_tasks.add_task(run_training)

        return {
            "id": experiment_id,
            "name": request.name,
            "status": "running",
            "message": "Training started",
        }

    def train_experiment_sync(
        experiment_id: int,
        dataset_path: str,
        target_column: str,
        task: Optional[str],
        n_trials: int,
        test_size: float,
        get_db_func,
        models_dir_path,
        time_column: Optional[str] = None,
        split_by: str = "row",
        gap: int | str = 0,
        entity_column: Optional[str] = None,
    ):
        """Run training for an experiment (synchronous)."""

        def transition(status: str) -> None:
            logger.info("Training %s", status, extra={"job_id": experiment_id})
            if metrics is not None:
                metrics.jobs.labels(status).inc()

        transition("running")
        try:
            conn = get_db_func()
        except sqlite3.Error:
            transition("failed")
            raise
        c = conn.cursor()

        def update_progress(progress: int, message: str, status: str = "running"):
            """Update experiment progress in database."""
            c.execute(
                """
                UPDATE experiments SET progress = ?, message = ?, status = ? WHERE id = ?
            """,
                (progress, message, status, experiment_id),
            )
            conn.commit()

        try:
            update_progress(5, "Loading data...")

            # Load data
            filepath = data_path / dataset_path
            df = pd.read_csv(filepath) if filepath.suffix == ".csv" else pd.read_parquet(filepath)

            update_progress(10, "Preparing features...")

            X = df.drop(columns=[target_column])
            y = df[target_column]

            # Determine task
            actual_task = task
            if actual_task is None or actual_task == "auto":
                if y.dtype == "object" or y.nunique() < 20:
                    actual_task = "classification"
                else:
                    actual_task = "regression"

            update_progress(20, f"Training {actual_task} model...")

            # Train (walk-forward validation when a time column is given)
            trainer = AutoXGBTrainer(
                task=actual_task,
                n_trials=n_trials,
                time_column=time_column or None,
                split_by=split_by,
                entity_column=entity_column,
                gap=gap,
            )

            def on_trial(p: Dict[str, Any]):
                if metrics is not None and p.get("duration_seconds") is not None:
                    metrics.trials.observe(p["duration_seconds"])
                pct = 20 + int(60 * p["trial"] / max(1, p["n_trials"]))
                best = p.get("best_value")
                best_txt = f", best {p['metric']} {abs(best):.4f}" if best is not None else ""
                update_progress(pct, f"Optuna trial {p['trial']}/{p['n_trials']}{best_txt}")

            started = perf_counter()
            trainer.fit(X, y, test_size=test_size, progress_callback=on_trial)
            training_seconds = perf_counter() - started

            update_progress(80, "Evaluating model...")

            # Get metrics from training_metrics attribute
            training_metrics = trainer.training_metrics or {}

            # Save model
            model_path = models_dir_path / f"experiment_{experiment_id}.pkl"
            trainer.save(str(model_path))

            update_progress(90, "Computing SHAP feature importance...")

            # Mean |SHAP| on the held-out rows; fall back to XGBoost gain importance
            feature_importance = []
            try:
                from autoxgb.explainability.shap_analyzer import SHAPAnalyzer

                assert trainer.preprocessor is not None and trainer.holdout_features_ is not None
                X_hold = trainer.preprocessor.transform(trainer.holdout_features_)
                if len(X_hold) > 500:
                    X_hold = X_hold.sample(n=500, random_state=0)
                analyzer = SHAPAnalyzer(trainer.model).fit(X_hold)
                analyzer.explain(X_hold)
                imp = analyzer.get_feature_importance().head(20)
                feature_importance = [
                    {"feature": r.feature, "importance": float(r.importance), "kind": "mean_abs_shap"}  # type: ignore[arg-type]  # pandas-stubs: itertuples fields are Scalar
                    for r in imp.itertuples()
                ]
            except Exception:
                if trainer.model is not None and trainer.feature_names:
                    importances = trainer.model.feature_importances_
                    feature_importance = [
                        {"feature": name, "importance": float(imp), "kind": "gain"}
                        for name, imp in sorted(
                            zip(trainer.feature_names, importances),
                            key=lambda x: x[1],
                            reverse=True,
                        )[:20]
                    ]

            # Validation scheme + walk-forward folds live in the experiment config
            row = c.execute(
                "SELECT config FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
            config = json.loads(row["config"]) if row and row["config"] else {}
            config["training_seconds"] = training_seconds
            config["validation"] = trainer.validation_summary()
            config["walk_forward"] = trainer.walk_forward_results
            c.execute(
                "UPDATE experiments SET config = ? WHERE id = ?",
                (json.dumps(config, default=str), experiment_id),
            )

            update_progress(95, "Saving results...")

            # Update experiment
            c.execute(
                """
                UPDATE experiments
                SET status = 'completed', progress = 100, metrics = ?, model_path = ?,
                    feature_importance = ?, completed_at = ?, task = ?, message = ?
                WHERE id = ?
            """,
                (
                    json.dumps(training_metrics),
                    model_path.relative_to(data_path).as_posix(),
                    json.dumps(feature_importance),
                    datetime.now(timezone.utc).isoformat(),
                    actual_task,
                    "Training complete!",
                    experiment_id,
                ),
            )

            # Create model record
            c.execute(
                """
                INSERT INTO models (name, experiment_id, filepath, task, metrics)
                VALUES (?, ?, ?, ?, ?)
            """,
                (
                    f"Model from Experiment {experiment_id}",
                    experiment_id,
                    model_path.relative_to(data_path).as_posix(),
                    actual_task,
                    json.dumps(training_metrics),
                ),
            )

            conn.commit()
            transition("completed")

        except Exception as e:
            transition("failed")
            c.execute(
                """
                UPDATE experiments SET status = 'failed', message = ?, progress = 0 WHERE id = ?
            """,
                (str(e), experiment_id),
            )
            conn.commit()

        finally:
            conn.close()

    @api.get("/experiments/{experiment_id}/model-card")
    async def get_model_card(experiment_id: int):
        """Generate a Markdown model card for a completed experiment."""
        from autoxgb.reporting.model_card import ModelCardGenerator

        conn = get_db()
        row = conn.execute(
            """
            SELECT e.*, d.name as dataset_name, d.rows as dataset_rows
            FROM experiments e LEFT JOIN datasets d ON e.dataset_id = d.id
            WHERE e.id = ?
            """,
            (experiment_id,),
        ).fetchone()
        conn.close()
        if not row:
            raise HTTPException(status_code=404, detail="Experiment not found")
        if row["status"] != "completed" or not row["model_path"]:
            raise HTTPException(status_code=409, detail="Experiment has not completed")

        trainer = AutoXGBTrainer.load(data_path / row["model_path"])
        config = json.loads(row["config"]) if row["config"] else {}
        metrics = json.loads(row["metrics"]) if row["metrics"] else {}
        importance = json.loads(row["feature_importance"]) if row["feature_importance"] else []
        validation = config.get("validation") or {}
        wf = config.get("walk_forward")

        card = ModelCardGenerator(
            model_name=row["name"],
            model_version=f"experiment-{experiment_id}",
            model_type="XGBoost (AutoXGBoost)",
            task_type=row["task"] or trainer.task,
        )
        card.add_training_details(
            n_samples=int(row["dataset_rows"] or 0),
            training_duration=config.get("training_seconds"),
            validation_strategy=validation.get("description", "holdout"),
            validation_info=validation,
            manifest=trainer.manifest,
            test_size=float(config.get("test_size", 0.2)),
        )
        card.add_performance_metrics(
            {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
            dataset=validation.get("holdout_label", "holdout"),
        )
        if wf:
            card.add_performance_metrics(
                {f"{k} (mean of {wf['n_splits']} folds)": v for k, v in wf["mean"].items()},
                dataset="walk-forward",
            )
        encoder = trainer.preprocessor
        card.add_feature_info(
            feature_names=trainer.feature_names,
            encoded=True,
            categorical_features=encoder.categorical_cols_ if encoder is not None else None,
            numerical_features=encoder.numerical_cols_ if encoder is not None else None,
            feature_importance={f["feature"]: f["importance"] for f in importance},
        )
        card.add_hyperparameters(trainer.best_params or {})
        card.add_intended_use(
            [
                f"Decision support for predicting `{row['target_column']}` on data like "
                f"`{row['dataset_name']}`. Outputs should be reviewed by a qualified person.",
            ]
        )
        card.add_limitations(
            [
                "Metrics are historical estimates on the validation scheme above, not guarantees.",
                "Re-validate after any change in data source, population or market regime.",
            ]
        )
        text = card.generate()
        if importance and importance[0].get("kind") == "mean_abs_shap":
            text = text.replace(
                "### Top 10 Most Important Features",
                "### Top 10 Most Important Features (mean |SHAP| on held-out rows)",
            )
        return {"experiment_id": experiment_id, "markdown": text}

    @api.delete("/experiments/{experiment_id}")
    async def delete_experiment(experiment_id: int):
        """Delete an experiment."""
        conn = get_db()
        c = conn.cursor()
        c.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
        conn.commit()
        conn.close()
        return {"status": "deleted", "id": experiment_id}

    @api.get("/train/{experiment_id}/status")
    async def get_training_status(experiment_id: int):
        """Get training status."""
        conn = get_db()
        c = conn.cursor()
        row = c.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Experiment not found")

        return {
            "experimentId": row["id"],
            "status": row["status"],
            "progress": row["progress"] or 0,
            "message": row["message"],
            "metrics": json.loads(row["metrics"]) if row["metrics"] else None,
        }

    # ============================================================
    # Models
    # ============================================================

    _MODEL_SELECT = """
        SELECT m.*, e.name as experiment_name
        FROM models m
        LEFT JOIN experiments e ON m.experiment_id = e.id
    """

    def _model_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        """Serialise a models row in the camelCase shape the Studio expects."""
        m = dict(row)
        filepath = data_path / m["filepath"]
        return {
            "id": m["id"],
            "name": m["name"],
            "experimentId": m["experiment_id"],
            "experimentName": m.get("experiment_name") or "Unknown",
            "task": m.get("task"),
            "metrics": json.loads(m["metrics"]) if m.get("metrics") else {},
            "isActive": bool(m.get("is_active")),
            "fileSize": filepath.stat().st_size if filepath.exists() else 0,
            "createdAt": m.get("created_at") or "",
        }

    def _model_row(model_id: int) -> sqlite3.Row:
        conn = get_db()
        row = conn.execute(_MODEL_SELECT + " WHERE m.id = ?", (model_id,)).fetchone()
        conn.close()
        if not row:
            raise HTTPException(status_code=404, detail="Model not found")
        return row

    @api.get("/models")
    async def list_models():
        """List all models."""
        conn = get_db()
        rows = conn.execute(_MODEL_SELECT + " ORDER BY m.created_at DESC, m.id DESC").fetchall()
        conn.close()
        return [_model_to_dict(row) for row in rows]

    @api.get("/models/{model_id}")
    async def get_model(model_id: int):
        """Get model by ID."""
        return _model_to_dict(_model_row(model_id))

    @api.get("/models/{model_id}/download")
    async def download_model(model_id: int):
        """Download the pickled model file. Only load pickles you trust."""
        filepath = data_path / _model_row(model_id)["filepath"]
        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Model file not found")
        return FileResponse(
            str(filepath),
            media_type="application/octet-stream",
            filename=f"autoxgb_model_{model_id}.pkl",
        )

    @api.delete("/models/{model_id}")
    async def delete_model(model_id: int):
        """Delete a model."""
        conn = get_db()
        c = conn.cursor()
        row = c.execute("SELECT filepath FROM models WHERE id = ?", (model_id,)).fetchone()

        if row:
            filepath = data_path / row["filepath"]
            if filepath.exists():
                filepath.unlink()
            for suffix in SIDECARS:
                Path(str(filepath) + suffix).unlink(missing_ok=True)

        c.execute("DELETE FROM models WHERE id = ?", (model_id,))
        conn.commit()
        conn.close()

        return {"status": "deleted", "id": model_id}

    @api.patch("/models/{model_id}/active")
    async def set_model_active(
        model_id: int,
        request: Optional[ActiveRequest] = None,
        is_active: Optional[bool] = None,
    ):
        """Set model as active/inactive (JSON body ``{"isActive": bool}`` or ``?is_active=``)."""
        _model_row(model_id)
        if request is not None:
            is_active = request.isActive
        elif is_active is None:
            is_active = True
        conn = get_db()
        c = conn.cursor()

        if is_active:
            # Deactivate all others first
            c.execute("UPDATE models SET is_active = 0")

        c.execute("UPDATE models SET is_active = ? WHERE id = ?", (1 if is_active else 0, model_id))
        conn.commit()
        conn.close()

        return {"status": "updated", "id": model_id, "isActive": is_active}

    @api.post("/models/{model_id}/predict")
    async def predict_with_model(model_id: int, request: PredictRequest):
        """Make predictions with a model."""
        conn = get_db()
        c = conn.cursor()
        row = c.execute("SELECT filepath FROM models WHERE id = ?", (model_id,)).fetchone()
        conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Model not found")

        filepath = data_path / row["filepath"]
        if not filepath.exists():
            raise HTTPException(status_code=404, detail="Model file not found")
        if not request.data:
            raise HTTPException(status_code=422, detail="data must contain at least one record")

        trainer = AutoXGBTrainer.load(str(filepath))
        df = pd.DataFrame(request.data)
        try:
            predictions = trainer.predict(df)
        except Exception as exc:  # surface missing/ill-typed columns as a client error
            raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")

        result: Dict[str, Any] = {
            "predictions": (
                predictions.tolist() if hasattr(predictions, "tolist") else list(predictions)
            )
        }
        if trainer.task == "classification" and trainer.classes_ is not None:
            result["classes"] = [c.item() if hasattr(c, "item") else c for c in trainer.classes_]
            result["probabilities"] = trainer.predict_proba(df).tolist()
        return result

    # ============================================================
    # Chat
    # ============================================================

    @api.post("/chat")
    async def chat(request: ChatRequest):
        """Process chat message."""
        assistant = ConversationalAssistant()

        # Load context if provided
        if request.context.get("dataset_id"):
            conn = get_db()
            c = conn.cursor()
            row = c.execute(
                "SELECT * FROM datasets WHERE id = ?", (request.context["dataset_id"],)
            ).fetchone()
            conn.close()

            if row:
                try:
                    df = pd.read_csv(data_path / row["filepath"])
                    assistant.load_dataset(df, row["name"])

                    if request.context.get("target_column"):
                        assistant.set_target(request.context["target_column"])
                except Exception:
                    pass

        response = assistant.chat(request.message)

        # Response is a dict with 'message', 'intent', and 'actions' keys
        return {
            "message": response.get("message", ""),
            "intent": response.get("intent", "unknown"),
            "actions": response.get("actions", []),
        }

    # ============================================================
    # Pipelines (already implemented - just mount under /api)
    # ============================================================

    pipelines_dir = data_path / "pipelines"
    pipelines_dir.mkdir(exist_ok=True)
    pipeline_engine = PipelineEngine(output_dir=str(pipelines_dir))

    @api.get("/pipelines/templates")
    async def list_templates():
        """List available pipeline templates."""
        return {
            "templates": [
                {"name": name, "description": desc}
                for name, desc in PipelineTemplates.list_templates().items()
            ]
        }

    @api.get("/pipelines")
    async def list_pipelines():
        """List all pipelines."""
        pipelines = pipeline_engine.list_pipelines()
        return {"pipelines": [p.to_dict() for p in pipelines]}

    @api.get("/pipelines/{pipeline_id}")
    async def get_pipeline(pipeline_id: str):
        """Get pipeline by ID."""
        pipeline = pipeline_engine.load_pipeline(pipeline_id)
        if not pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        return pipeline.to_dict()

    # ============================================================
    # WebSocket
    # ============================================================

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """WebSocket connection for real-time updates."""
        await websocket.accept()

        with connections_lock:
            active_connections.add(websocket)

        try:
            while True:
                data = await websocket.receive_text()
                # Handle ping/pong or other messages
                if data == "ping":
                    await websocket.send_text("pong")
        except WebSocketDisconnect:
            pass
        finally:
            with connections_lock:
                active_connections.discard(websocket)

    # ============================================================
    # Root endpoints (outside /api)
    # ============================================================

    @app.get("/")
    async def root():
        return {"name": "AutoXGBoost API", "version": "1.0.0", "docs": "/docs"}

    @app.get("/health")
    async def health():
        return {"status": "healthy", "service": "autoxgb-api"}

    @app.get("/ready")
    def ready():
        """Check storage without creating a missing database or changing its data."""
        try:
            with tempfile.NamedTemporaryFile(dir=data_path) as probe:
                probe.write(b"1")
                probe.flush()
        except OSError:
            raise HTTPException(status_code=503, detail="Data directory unavailable")
        try:
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=rw", uri=True, timeout=1)) as db:
                if db.execute("PRAGMA user_version").fetchone()[0] != len(MIGRATIONS):
                    raise HTTPException(status_code=503, detail="Studio schema version mismatch")
                # Exercise a real write transaction without touching any model rows.
                db.execute("UPDATE models SET id = id WHERE 0")
                db.rollback()
        except sqlite3.Error:
            raise HTTPException(status_code=503, detail="Database unavailable or not writable")
        return {"status": "ready"}

    # Mount API router
    app.include_router(api)

    return app


def get_app() -> FastAPI:
    """App factory used by ``autoxgb serve``.

    Reads ``AUTOXGB_DATA_DIR``, ``AUTOXGB_CORS_ORIGINS`` (comma-separated origins;
    default ``DEFAULT_CORS_ORIGINS``) and ``AUTOXGB_ALLOWED_HOSTS`` (comma-separated
    host names; default loopback only; ``*`` disables the Host check).
    """
    return create_app(
        data_dir=os.environ.get("AUTOXGB_DATA_DIR", "./data"),
        cors_origins=cors_origins_from_env(),
        allowed_hosts=allowed_hosts_from_env(),
    )


def __getattr__(name: str):
    # Lazily build the default ``app`` so importing this module has no side effects
    # (it used to create ./data in whatever directory it was imported from).
    if name == "app":
        return get_app()
    raise AttributeError(name)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False,
    data_dir: str = "./data",
    cors_origins: Optional[List[str]] = None,
):
    """Run the API server.

    ``cors_origins`` replaces the default origin allow-list. When ``host`` is not a
    loopback address and ``AUTOXGB_ALLOWED_HOSTS`` is unset, the Host check is
    turned off, since clients will use the machine's own name or address.
    """
    import uvicorn

    os.environ["AUTOXGB_DATA_DIR"] = str(data_dir)
    if cors_origins:
        os.environ[CORS_ORIGINS_ENV] = ",".join(validate_origins(cors_origins))
    if not is_loopback_host(host) and ALLOWED_HOSTS_ENV not in os.environ:
        os.environ[ALLOWED_HOSTS_ENV] = "*"
    from copy import deepcopy
    from uvicorn.config import LOGGING_CONFIG

    log_config = deepcopy(LOGGING_CONFIG)
    if json_logging():
        log_config["formatters"]["default"] = {"()": JsonFormatter}
        os.environ["AUTOXGB_PROGRESS_BAR"] = "0"
    uvicorn.run(
        "autoxgb.api.server:get_app",
        log_config=log_config,
        access_log=False,  # RequestLog uses route templates instead of raw paths and queries.
        factory=True,
        host=host,
        port=port,
        reload=reload,
    )


if __name__ == "__main__":
    run_server()
