"""Log AutoXGBoost runs to MLflow.

``log_to_mlflow`` records the chosen hyperparameters, holdout metrics,
per-fold walk-forward metrics (as steps, so they plot as a series), the
validation scheme, an optional model card, and the model itself as an MLflow
``pyfunc`` that takes the *raw* feature frame (preprocessing included)::

    import mlflow
    from autoxgb.integrations.mlflow import log_to_mlflow

    trainer.fit(X, y)
    with mlflow.start_run(run_name="credit-default"):
        info = log_to_mlflow(trainer, input_example=X.head(5))

    model = mlflow.pyfunc.load_model(info["model_uri"])
    model.predict(X_new)   # same output as trainer.predict(X_new)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.pyfunc import PythonModel

from autoxgb._model_files import SIDECARS
from autoxgb.training.trainer import AutoXGBTrainer


class AutoXGBPyfunc(PythonModel):
    """MLflow pyfunc wrapper around a pickled :class:`AutoXGBTrainer`.

    ``predict`` returns class labels (or values) by default; pass
    ``params={"proba": True}`` to get class probabilities for classifiers.
    """

    def load_context(self, context) -> None:
        self.trainer = AutoXGBTrainer.load(context.artifacts["trainer"])

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None):
        if params and params.get("proba") and self.trainer.task == "classification":
            proba = self.trainer.predict_proba(model_input)
            assert self.trainer.classes_ is not None  # set for classifiers by fit()
            return pd.DataFrame(proba, columns=[str(c) for c in self.trainer.classes_])
        return self.trainer.predict(model_input)


def log_to_mlflow(
    trainer: AutoXGBTrainer,
    artifact_path: str = "model",
    input_example: pd.DataFrame | None = None,
    model_card: str | None = None,
    registered_model_name: str | None = None,
) -> dict[str, Any]:
    """Log a fitted trainer to the active MLflow run (one is started if needed)."""
    if trainer.model is None:
        raise ValueError("Trainer is not fitted")

    run = mlflow.active_run() or mlflow.start_run()
    info = trainer.validation_summary()

    mlflow.log_params(
        {
            "task": trainer.task,
            "n_trials": trainer.n_trials,
            "optimisation_metric": trainer.optimisation_metric,
            "validation_strategy": info.get("strategy"),
            "time_column": trainer.time_column,
            "n_splits": info.get("n_splits"),
            "gap": info.get("gap"),
            **{f"xgb_{k}": v for k, v in (trainer.best_params or {}).items()},
        }
    )
    mlflow.set_tags({"autoxgb.validation": info.get("description", ""), "framework": "autoxgb"})

    holdout = {
        f"holdout_{k}": float(v)
        for k, v in (trainer.training_metrics or {}).items()
        if isinstance(v, (int, float))
    }
    mlflow.log_metrics(holdout)

    wf = trainer.walk_forward_results
    if wf:
        for fold in wf["folds"]:
            mlflow.log_metrics(
                {f"wf_{k}": float(v) for k, v in fold.items() if k != "fold"}, step=fold["fold"]
            )
        mlflow.log_metrics({f"wf_{k}_mean": v for k, v in wf["mean"].items()})
        mlflow.log_metrics({f"wf_{k}_std": v for k, v in wf["std"].items()})

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "validation.json").write_text(json.dumps(info, indent=2, default=str))
        mlflow.log_artifact(str(tmp_path / "validation.json"))
        if model_card:
            (tmp_path / "model_card.md").write_text(model_card)
            mlflow.log_artifact(str(tmp_path / "model_card.md"))

        pkl = tmp_path / "trainer.pkl"
        trainer.save(pkl)
        kwargs: dict[str, Any] = {}
        if input_example is not None:
            from mlflow.models import infer_signature

            kwargs["input_example"] = input_example
            # Declaring the ``proba`` param lets callers request probabilities.
            kwargs["signature"] = infer_signature(
                input_example, trainer.predict(input_example), params={"proba": False}
            )
        if registered_model_name:
            kwargs["registered_model_name"] = registered_model_name
        model_info = _log_pyfunc(artifact_path, pkl, kwargs)

    return {"run_id": run.info.run_id, "model_uri": model_info.model_uri}


def _log_pyfunc(artifact_path: str, pkl: Path, kwargs: dict[str, Any]):
    artifacts = {"trainer": str(pkl)}
    for suffix in SIDECARS:
        sidecar = Path(str(pkl) + suffix)
        if sidecar.exists():
            artifacts["trainer" + suffix] = str(sidecar)
    common = dict(
        python_model=AutoXGBPyfunc(),
        artifacts=artifacts,
        **kwargs,
    )
    try:  # MLflow >= 2.20 prefers ``name``
        return mlflow.pyfunc.log_model(name=artifact_path, **common)
    except TypeError:
        return mlflow.pyfunc.log_model(artifact_path=artifact_path, **common)
