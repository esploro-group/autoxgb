"""Studio training runs in the shared job runner's child process."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Dict

import pandas as pd

from autoxgb import AutoXGBTrainer
from autoxgb._jobs import Worker
from autoxgb._model_files import SIDECARS


def train_experiment(job: Worker) -> None:
    data_path = job.path.parent
    models_dir = data_path / "models"
    with job.writing() as db:
        row = db.execute(
            """SELECT e.*, d.filepath FROM experiments e
               JOIN training_jobs j ON e.id=j.experiment_id JOIN datasets d ON d.id=e.dataset_id
               WHERE j.job_id=?""",
            (job.job_id,),
        ).fetchone()
    if not row:
        raise ValueError("Experiment or dataset no longer exists")
    experiment_id = row["id"]
    dataset_path = row["filepath"]
    target_column = row["target_column"]
    task = row["task"]
    config = json.loads(row["config"])
    n_trials = config["n_trials"]
    test_size = config["test_size"]
    time_column = config["timestamp_column"]
    split_by = config["split_by"]
    entity_column = config["entity_column"]
    gap = config["gap"]

    def update_progress(progress: int, message: str) -> None:
        with job.writing() as db:
            db.execute(
                "UPDATE experiments SET progress=?,message=?,status='running' WHERE id=?",
                (progress, message, experiment_id),
            )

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

    # Older queued experiments predate the choice of tuning strategy.
    trainer = AutoXGBTrainer(
        task=actual_task,
        n_trials=n_trials,
        time_column=time_column or None,
        split_by=split_by,
        cv=config.get("cv", "walk_forward"),
        label_horizon=config.get("label_horizon", 0),
        embargo=config.get("embargo", 0),
        entity_column=entity_column,
        gap=gap,
    )

    def on_trial(p: Dict[str, Any]):
        job.progress(p)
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

    config["training_seconds"] = training_seconds
    config["validation"] = trainer.validation_summary()
    config["walk_forward"] = trainer.walk_forward_results
    update_progress(95, "Saving results...")
    model_path = models_dir / f"experiment_{experiment_id}.pkl"
    filename = model_path.relative_to(data_path).as_posix()
    metrics = json.dumps(training_metrics)
    with TemporaryDirectory(dir=models_dir) as temp:
        staged = Path(temp) / model_path.name
        trainer.save(staged)

        def publish(db: sqlite3.Connection) -> None:
            db.execute(
                """UPDATE experiments SET status='completed', progress=100, metrics=?, model_path=?,
                    feature_importance=?, completed_at=?, task=?, message='Training complete!', config=?
                    WHERE id=?""",
                (
                    metrics,
                    filename,
                    json.dumps(feature_importance),
                    datetime.now(timezone.utc).isoformat(),
                    actual_task,
                    json.dumps(config, default=str),
                    experiment_id,
                ),
            )
            db.execute(
                "INSERT INTO models (name, experiment_id, filepath, task, metrics) VALUES (?, ?, ?, ?, ?)",
                (
                    f"Model from Experiment {experiment_id}",
                    experiment_id,
                    filename,
                    actual_task,
                    metrics,
                ),
            )
            for suffix in SIDECARS:
                sidecar = Path(str(staged) + suffix)
                if sidecar.exists():
                    sidecar.replace(models_dir / sidecar.name)
            staged.replace(model_path)

        job.finish(publish)
