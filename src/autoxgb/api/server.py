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
    APIRouter,
    BackgroundTasks,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal
import pandas as pd
import json
import os
import shutil
import uuid
import sqlite3
import tempfile
from contextlib import asynccontextmanager, closing
from pathlib import Path

# AutoXGBoost imports
from autoxgb import AutoXGBTrainer
from autoxgb._model_files import SIDECARS
from autoxgb._jobs import JobRunner
from autoxgb.api._training import train_experiment
from autoxgb._studio_data import DATABASE, MIGRATIONS, migrate, read_dataset
from autoxgb.validation.splitter import parse_gap
from autoxgb.assistant import SuggestionsEngine
from autoxgb.pipelines import PipelineEngine, PipelineTemplates
from autoxgb.api.observability import Metrics, RequestLog, server_error
from autoxgb.utils.logger import JsonFormatter, json_logging, setup_logger
from autoxgb.workspace import SUPPORTED_SUFFIXES
from autoxgb.api.auth import (
    NO_AUTH_WARNING,
    BearerTokenGuard,
    TokenStore,
    load_token_store,
)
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
    tokens: Optional[TokenStore] = None,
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
        tokens: Bearer tokens and their scopes (see ``autoxgb/api/auth.py``). ``None``
            (the default) turns authentication off. When set, every route except
            ``/health`` needs ``Authorization: Bearer <token>`` with the route's scope.
            ``get_app()`` reads them from ``AUTOXGB_API_TOKENS_FILE`` or
            ``AUTOXGB_API_TOKENS``.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            jobs.close()

    app = FastAPI(
        lifespan=lifespan,
        title="AutoXGBoost API",
        description="ML API for AutoXGBoost Studio",
        version="1.0.0",
    )

    # Optional bearer tokens (innermost, so CORS answers preflights and adds its
    # headers to 401/403 responses).
    if tokens is not None:
        app.add_middleware(BearerTokenGuard, store=tokens)
    # Cross-origin policy. Without tokens the API has no authentication, so only the
    # Studio's own origins may call it from a browser (see autoxgb/api/security.py).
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

    jobs = JobRunner(db_path, logger, metrics=metrics)

    def get_db():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        return conn

    # API Router with /api prefix
    api = APIRouter(prefix="/api")

    # ============================================================
    # Request/Response Models
    # ============================================================

    class TrainRequest(BaseModel):
        dataset_id: int
        name: str = "Experiment"
        target_column: str
        task: Optional[Literal["auto", "classification", "regression", "forecasting"]] = "auto"
        timestamp_column: Optional[str] = None
        split_by: Literal["row", "period"] = "row"
        cv: Literal["walk_forward", "purged_kfold"] = "walk_forward"
        label_horizon: int = Field(default=0, ge=0, strict=True)
        embargo: int = Field(default=0, ge=0, strict=True)
        entity_column: Optional[str] = None
        gap: int | str = 0
        n_trials: int = Field(default=50, ge=1, strict=True)
        test_size: float = Field(default=0.2, gt=0, lt=1, allow_inf_nan=False)
        horizon: Optional[int] = 30
        frequency: Optional[str] = "D"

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

        recent_experiments = c.execute("""
            SELECT id, name, status, progress, created_at
            FROM experiments ORDER BY created_at DESC LIMIT 5
        """).fetchall()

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
                if filepath.suffix == ".csv":
                    df = pd.read_csv(filepath, nrows=100)
                else:
                    df = read_dataset(filepath).head(100)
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
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise HTTPException(
                status_code=400, detail="Only .csv, .parquet and .pq files are supported"
            )

        # Generate unique filename, with one suffix per format for the code that reads it back
        ext = ".csv" if suffix == ".csv" else ".parquet"
        unique_name = f"{uuid.uuid4()}{ext}"
        filepath = datasets_dir / unique_name

        # Save file
        with open(filepath, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Load and analyze
        try:
            df = read_dataset(filepath)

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
        c.execute("BEGIN IMMEDIATE")
        if c.execute(
            "SELECT 1 FROM experiments WHERE dataset_id=? AND status IN ('queued','running','cancelling')",
            (dataset_id,),
        ).fetchone():
            conn.close()
            raise HTTPException(
                status_code=409, detail="Cancel training before deleting the dataset"
            )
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
        df = read_dataset(filepath)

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
        jobs.recover()
        conn = get_db()
        c = conn.cursor()
        rows = c.execute("""
            SELECT e.*, d.name as dataset_name
            FROM experiments e
            LEFT JOIN datasets d ON e.dataset_id = d.id
            ORDER BY e.created_at DESC
        """).fetchall()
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
        jobs.recover()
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
    async def create_experiment(request: TrainRequest):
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
        if request.cv == "purged_kfold" and not request.timestamp_column:
            raise HTTPException(status_code=422, detail="purged_kfold requires a timestamp_column")
        if request.cv != "purged_kfold" and (request.label_horizon or request.embargo):
            raise HTTPException(
                status_code=422, detail="label_horizon and embargo require cv='purged_kfold'"
            )

        config = {
            "n_trials": request.n_trials,
            "test_size": request.test_size,
            "timestamp_column": request.timestamp_column,
            "split_by": request.split_by,
            "cv": request.cv,
            "label_horizon": request.label_horizon,
            "embargo": request.embargo,
            "entity_column": request.entity_column,
            "gap": request.gap,
            "horizon": request.horizon,
            "frequency": request.frequency,
        }

        def insert(db: sqlite3.Connection) -> int:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT column_names FROM datasets WHERE id=?", (request.dataset_id,)
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Dataset not found")
            if row["column_names"] is not None:
                columns = set(json.loads(row["column_names"]))
                for label, column in (
                    ("target_column", request.target_column),
                    ("timestamp_column", request.timestamp_column),
                    ("entity_column", request.entity_column),
                ):
                    if column is not None and column not in columns:
                        raise HTTPException(
                            status_code=422,
                            detail=f"{label} '{column}' is not in the dataset",
                        )
            cursor = db.execute(
                """INSERT INTO experiments (name, dataset_id, target_column, task, status, config)
                   VALUES (?, ?, ?, ?, 'queued', ?)""",
                (
                    request.name,
                    request.dataset_id,
                    request.target_column,
                    request.task,
                    json.dumps(config),
                ),
            )
            assert cursor.lastrowid is not None
            return cursor.lastrowid

        key = jobs.submit(train_experiment, {}, create_experiment=insert)
        with closing(get_db()) as db:
            experiment_id = db.execute(
                "SELECT experiment_id FROM training_jobs WHERE job_id=?", (key,)
            ).fetchone()[0]
        return {
            "id": experiment_id,
            "name": request.name,
            "status": "queued",
            "message": "Training queued",
        }

    @api.post("/train/{experiment_id}/cancel")
    async def cancel_training(experiment_id: int):
        with closing(get_db()) as db:
            row = db.execute(
                "SELECT job_id FROM training_jobs WHERE experiment_id=?", (experiment_id,)
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Training job not found")
        return {"experimentId": experiment_id, "status": jobs.cancel(row[0])}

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
            model_format=trainer.saved_format_,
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
                dataset=(
                    "purged k-fold"
                    if validation.get("strategy") == "purged_kfold"
                    else "walk-forward"
                ),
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
        c.execute("BEGIN IMMEDIATE")
        if c.execute(
            "SELECT 1 FROM experiments WHERE id=? AND status IN ('queued','running','cancelling')",
            (experiment_id,),
        ).fetchone():
            conn.close()
            raise HTTPException(
                status_code=409, detail="Cancel training before deleting the experiment"
            )
        c.execute("DELETE FROM training_jobs WHERE experiment_id=?", (experiment_id,))
        c.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
        conn.commit()
        conn.close()
        return {"status": "deleted", "id": experiment_id}

    @api.get("/train/{experiment_id}/status")
    async def get_training_status(experiment_id: int):
        """Get training status."""
        jobs.recover()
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
    # Pipelines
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
        try:
            pipeline = pipeline_engine.load_pipeline(pipeline_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        if not pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")
        return pipeline.to_dict()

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
    default ``DEFAULT_CORS_ORIGINS``), ``AUTOXGB_ALLOWED_HOSTS`` (comma-separated
    host names; default loopback only; ``*`` disables the Host check) and
    ``AUTOXGB_API_TOKENS_FILE`` / ``AUTOXGB_API_TOKENS`` (bearer tokens; unset means
    no authentication).
    """
    return create_app(
        data_dir=os.environ.get("AUTOXGB_DATA_DIR", "./data"),
        cors_origins=cors_origins_from_env(),
        allowed_hosts=allowed_hosts_from_env(),
        tokens=load_token_store(),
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
    insecure_no_auth: bool = False,
):
    """Run the API server.

    ``cors_origins`` replaces the default origin allow-list. When ``host`` is not a
    loopback address and ``AUTOXGB_ALLOWED_HOSTS`` is unset, the Host check is
    turned off, since clients will use the machine's own name or address. Binding to
    a non-loopback address without tokens logs a warning unless ``insecure_no_auth``.
    """
    import uvicorn

    tokens = load_token_store()  # fail fast on a malformed token file
    if tokens is None and not is_loopback_host(host) and not insecure_no_auth:
        setup_logger("autoxgb.studio", stderr=True).warning(
            NO_AUTH_WARNING.format(service="The Studio API", host=host)
        )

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
