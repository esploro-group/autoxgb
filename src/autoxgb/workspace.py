"""A file-backed workspace of trained models.

The workspace is the shared engine behind the MCP server (and usable on its
own). It owns a directory -- ``$AUTOXGB_HOME`` or ``~/.autoxgb`` by default --
with one sub-directory per trained model::

    <root>/models/<model_id>/model.pkl      # pickled AutoXGBTrainer
    <root>/models/<model_id>/meta.json      # metrics, walk-forward folds, SHAP
    <root>/models/<model_id>/model_card.intervals.json  # optional aggregate holdout intervals
    <root>/models/<model_id>/monitoring.json  # latest PSI aggregates
    <root>/models/<model_id>/comparison-<challenger>.json  # latest paired results
    <root>/models/<model_id>/model_card.groups.md  # optional aggregate holdout section
    <root>/models/<model_id>/model_card.md  # written by ``model_card()``
    <root>/models/<model_id>/model_card.json  # machine-readable companion

Models are only ever loaded from inside the workspace (by id), never from an
arbitrary path, because loading a pickle executes code.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from autoxgb import __version__
from autoxgb.templates.markets import MARKET_TEMPLATE, RESEARCH_NOTICE
from autoxgb.training.trainer import AutoXGBTrainer, split_evaluation_columns

if TYPE_CHECKING:
    from autoxgb.governance.experiment import GovernedExperiment

SUPPORTED_SUFFIXES = {".csv", ".parquet", ".pq"}


def _default_root(root: str | Path | None = None) -> Path:
    root = root or os.environ.get("AUTOXGB_HOME") or Path.home() / ".autoxgb"
    return Path(root).expanduser().resolve()


def _nothing_to_record() -> None:
    return None


class WorkspaceError(ValueError):
    """Raised for user-facing errors (bad path, unknown model, bad column)."""


def _require_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise WorkspaceError(f"{name} must be an integer >= 1")
    return int(value)


def _jsonable(value: Any) -> Any:
    """Convert numpy / pandas scalars and NaN into plain JSON values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    return value


class Workspace:
    """Train, store, explain and document models in a directory."""

    def __init__(
        self,
        root: str | Path | None = None,
        allowed_dirs: list[str | Path] | None = None,
    ) -> None:
        self.root = _default_root(root)
        self.models_dir = self.root / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._experiment_index_lock = threading.Lock()
        self._experiment_ledger_cache: dict[
            str, tuple[tuple[int, int, int], tuple[tuple[str, str | None], ...]]
        ] = {}
        self._model_experiment_index: dict[str, str] = {}
        self._model_hash_index: dict[str, tuple[str, str]] = {}

        if allowed_dirs is None:
            env = os.environ.get("AUTOXGB_ALLOWED_DIRS", "")
            allowed_dirs = [p for p in env.split(os.pathsep) if p.strip()]
        self.allowed_dirs = [Path(p).expanduser().resolve() for p in allowed_dirs]

    # ------------------------------------------------------------------ data

    def _resolve_allowed_path(self, path: str | Path) -> Path:
        """Resolve ``path`` (symlinks and ``..`` included) and enforce the allowlist."""
        p = Path(path).expanduser().resolve()
        if self.allowed_dirs and not any(p.is_relative_to(d) for d in self.allowed_dirs):
            raise WorkspaceError(
                f"{p} is outside AUTOXGB_ALLOWED_DIRS ({', '.join(map(str, self.allowed_dirs))})"
            )
        return p

    def resolve_data_path(self, path: str | Path) -> Path:
        """Resolve a dataset path and enforce the optional directory allowlist."""
        p = self._resolve_allowed_path(path)
        if not p.exists():
            raise WorkspaceError(f"Data file not found: {p}")
        if p.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise WorkspaceError(f"Unsupported file type {p.suffix!r}; use .csv or .parquet")
        return p

    def resolve_reason_code_path(self, path: str | Path) -> Path:
        """Resolve a reason-code table path and enforce the optional directory allowlist.

        The table format (YAML or CSV) is checked when the table is loaded.
        """
        p = self._resolve_allowed_path(path)
        if not p.is_file():
            raise WorkspaceError(f"Reason-code table not found: {p}")
        return p

    def load_data(self, path: str | Path) -> pd.DataFrame:
        p = self.resolve_data_path(path)
        if p.suffix.lower() == ".csv":
            return pd.read_csv(p)
        return pd.read_parquet(p)

    def profile_dataset(self, path: str | Path, target: str | None = None) -> dict[str, Any]:
        """Summarise a dataset: shape, types, missingness, target balance, quality score."""
        from autoxgb.reporting.dataset_diagnostics import DatasetDiagnostics

        df = self.load_data(path)
        if target is not None and target not in df.columns:
            raise WorkspaceError(f"Target column {target!r} not found; columns: {list(df.columns)}")
        if df.empty:
            raise WorkspaceError(f"Dataset {path} has no rows or no columns; nothing to profile")
        diag = DatasetDiagnostics(df, target_column=target).analyze()

        columns = []
        for col in df.columns:
            s = df[col]
            columns.append(
                {
                    "name": col,
                    "dtype": str(s.dtype),
                    "missing_pct": round(float(s.isna().mean() * 100), 2),
                    "n_unique": int(s.nunique()),
                }
            )

        time_columns = [c for c in df.columns if c != target and _looks_like_time(df[c], c)]
        out: dict[str, Any] = {
            "path": str(self.resolve_data_path(path)),
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "duplicate_rows": int(diag["basic_info"]["duplicates"]),
            "columns": columns,
            "quality_score": diag["data_quality_score"],
            "high_correlations": (
                diag["correlations"].get("high_correlations", [])[:10]
                if isinstance(diag.get("correlations"), dict)
                else []
            ),
            "likely_time_columns": time_columns,
            "time_column_stats": {c: _time_column_stats(df[c]) for c in time_columns},
        }
        if target is not None:
            y = df[target]
            if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 20:
                counts = y.value_counts(normalize=True).sort_index()
                out["target"] = {
                    "name": target,
                    "suggested_task": "classification",
                    "class_balance": {str(k): round(float(v), 4) for k, v in counts.items()},
                }
            else:
                out["target"] = {
                    "name": target,
                    "suggested_task": "regression",
                    "mean": float(y.mean()),
                    "std": float(y.std()),
                }
        return _jsonable(out)

    # ----------------------------------------------------------------- train

    def train(
        self,
        data_path: str | Path,
        target: str,
        task: str = "auto",
        time_column: str | None = None,
        n_trials: int = 20,
        n_splits: int = 5,
        gap: int | str = 0,
        test_size: float = 0.2,
        metric: str | None = None,
        template: str | None = None,
        name: str | None = None,
        random_seed: int = 42,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        split_by: str = "row",
        entity_column: str | None = None,
        cv: str = "walk_forward",
        label_horizon: int = 0,
        embargo: int = 0,
        pruning: bool = False,
        n_jobs: int | None = None,
        device: str | None = None,
        optuna_jobs: int = 1,
        early_stopping_rounds: int | None = None,
        calibration: str | None = None,
        monotone_constraints: dict[str, int] | None = None,
        evaluation_only_columns: list[str] | None = None,
        min_group_size: int = 30,
    ) -> dict[str, Any]:
        """Train a model and register it in the workspace. Returns the model record."""
        market = template == MARKET_TEMPLATE
        if market:
            if entity_column is not None:
                raise WorkspaceError("entity_column would exclude recurring symbols from training")
            if time_column not in (None, "timestamp"):
                raise WorkspaceError("Market returns require time_column='timestamp'")
            time_column, split_by, cv = "timestamp", "period", "purged_kfold"
            if isinstance(label_horizon, bool) or label_horizon < 0:
                raise WorkspaceError("Expected a positive market label horizon")
            label_horizon = label_horizon or 1
            if isinstance(embargo, bool) or embargo < 0:
                raise WorkspaceError("Expected a non-negative embargo")
            embargo = max(embargo, label_horizon)
            if task == "auto":
                task = "classification"
        df = self.load_data(data_path)
        if target not in df.columns:
            raise WorkspaceError(f"Target column {target!r} not found; columns: {list(df.columns)}")
        if time_column is not None and time_column not in df.columns:
            raise WorkspaceError(f"Time column {time_column!r} not found")
        df = df.dropna(subset=[target])

        df, groups = split_evaluation_columns(
            df,
            evaluation_only_columns,
            target=target,
            time_column=time_column,
            entity_column=entity_column,
        )
        if market:
            df = _get_template(MARKET_TEMPLATE).prepare(df, target, task)
        X = df.drop(columns=[target])
        returns = df[target] if market else None
        y = (df[target] > 0).astype(int) if market and task == "classification" else df[target]

        if entity_column is not None and entity_column not in X.columns:
            raise WorkspaceError(f"Entity column {entity_column!r} not found")

        template_report = None
        template_metric_names: list[str] = []
        alert_budget = None
        if template:
            tpl = _get_template(template)
            alert_budget = getattr(tpl, "alert_budget", None)
            template_metric_names = list(getattr(tpl, "evaluation_metrics", []))
            # Keep IDs out of derived features as well as the encoder.
            ids = X.pop(entity_column) if entity_column is not None else None
            template_report = tpl.validate_data(X)
            X = tpl.engineer_features(X)
            if ids is not None:
                X[entity_column] = ids

        started = time.time()
        trainer = AutoXGBTrainer(
            task=task,
            n_trials=n_trials,
            time_column=time_column,
            split_by=split_by,
            entity_column=entity_column,
            cv=cv,
            label_horizon=label_horizon,
            embargo=embargo,
            pruning=pruning,
            n_jobs=n_jobs,
            device=device,
            optuna_jobs=optuna_jobs,
            calibration=calibration,
            monotone_constraints=monotone_constraints,
            early_stopping_rounds=early_stopping_rounds,
            random_seed=random_seed,
            n_splits=n_splits,
            gap=gap,
            metric=metric,
        )
        trainer.fit(
            X,
            y,
            test_size=test_size,
            progress_callback=progress_callback,
            evaluation_only=groups,
            min_group_size=min_group_size,
            alert_budget=alert_budget,
            model_card_intervals=True,
            market_returns=returns,
        )
        duration = time.time() - started

        model_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        model_dir = self.models_dir / model_id
        model_dir.mkdir(parents=True)
        trainer.save(model_dir / "model.pkl")

        if trainer.holdout_intervals_ is not None:
            (model_dir / "model_card.intervals.json").write_text(
                json.dumps(trainer.holdout_intervals_, allow_nan=False), encoding="utf-8"
            )

        if trainer.holdout_group_report_ is not None:
            # Keep only the aggregate card section, separate from the model and metadata.
            (model_dir / "model_card.groups.md").write_text(
                trainer.holdout_group_report_, encoding="utf-8"
            )

        shap_top = self._shap_importance(trainer, X, top_k=20)
        metrics = trainer.training_metrics or {}

        meta = {
            "model_id": model_id,
            "name": name or f"{Path(data_path).stem}-{target}",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "autoxgb_version": __version__,
            "manifest": trainer.manifest,
            "model_format": trainer.saved_format_,
            "data_path": str(self.resolve_data_path(data_path)),
            "target": target,
            "task": trainer.task,
            "template": template,
            "template_validation": template_report,
            "time_column": time_column,
            "n_rows": int(len(df)),
            "n_features": len(trainer.feature_names or []),
            "input_columns": [c for c in df.columns if c not in (target, entity_column)],
            "classes": (
                [_jsonable(c) for c in trainer.classes_] if trainer.classes_ is not None else None
            ),
            "n_trials": n_trials,
            "optimisation_metric": trainer.optimisation_metric,
            "validation": trainer.validation_summary(),
            "metrics": trainer.training_metrics,
            # The template's headline metrics, copied from the holdout metrics above.
            "template_metrics": (
                {name: metrics[name] for name in template_metric_names if name in metrics}
                if template
                else None
            ),
            "walk_forward": trainer.walk_forward_results,
            "best_params": trainer.best_params,
            "shap_importance": shap_top,
            "training_seconds": round(duration, 2),
        }
        if trainer.monotone_constraints:
            meta["monotone_constraints"] = trainer.monotone_constraints
        if trainer.holdout_gains_ is not None:
            meta["gains_table"] = trainer.holdout_gains_.to_dict(orient="records")
        meta = _jsonable(meta)
        (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        self._refresh_artefact(model_id)
        return meta

    # ------------------------------------------------------------- registry

    def list_models(self) -> list[dict[str, Any]]:
        out = []
        for meta_path in sorted(self.models_dir.glob("*/meta.json"), reverse=True):
            meta = json.loads(meta_path.read_text())
            out.append(
                {
                    k: meta.get(k)
                    for k in (
                        "model_id",
                        "name",
                        "created_at",
                        "task",
                        "target",
                        "template",
                        "time_column",
                        "metrics",
                        "manifest",
                    )
                }
                | {"validation_strategy": (meta.get("validation") or {}).get("strategy")}
            )
        return out

    def get_model(self, model_id: str) -> dict[str, Any]:
        return json.loads((self._model_dir(model_id) / "meta.json").read_text())

    def inventory(self, model_id: str) -> dict[str, Any]:
        """Build an inventory from saved evidence without loading a pickle or dataset."""
        from autoxgb.reporting.inventory import build_inventory

        meta = self.get_model(model_id)
        folder = self._model_dir(model_id)
        monitoring = folder / "monitoring.json"
        return build_inventory(
            meta,
            json.loads(monitoring.read_text()) if monitoring.exists() else None,
            [json.loads(p.read_text()) for p in sorted(folder.glob("comparison-*.json"))],
        )

    def _refresh_artefact(self, model_id: str) -> None:
        """Record a fresh inventory snapshot and pin the saved reports."""
        from autoxgb.artefact import refresh_artefact

        folder = self._model_dir(model_id)
        if not (folder / "artefact.json").exists():
            return  # Legacy models have no save-time provenance sidecar.
        self._save_evidence(model_id, "inventory.json", self.inventory(model_id))
        experiment = self.governed_experiment(model_id)
        refresh_artefact(
            folder / "model.pkl", experiment_id=experiment.experiment_id if experiment else None
        )

    def _save_evidence(self, model_id: str, filename: str, data: dict[str, Any]) -> None:
        """Replace one aggregate report atomically so readers never see partial JSON."""
        folder = self._model_dir(model_id)
        temp = folder / f".{uuid.uuid4().hex}.tmp"
        try:
            temp.write_text(json.dumps(_jsonable(data), allow_nan=False))
            temp.replace(folder / filename)
        finally:
            temp.unlink(missing_ok=True)

    def invalidate_experiment_index(self, experiment_id: str | None = None) -> None:
        """Drop cached model-to-experiment ledger entries so the next lookup refreshes them."""
        with self._experiment_index_lock:
            if experiment_id is None:
                self._experiment_ledger_cache.clear()
                self._model_experiment_index.clear()
                self._model_hash_index.clear()
                return
            self._experiment_ledger_cache.pop(experiment_id, None)
            self._model_experiment_index = {
                mid: eid
                for mid, eid in self._model_experiment_index.items()
                if eid != experiment_id
            }
            self._model_hash_index = {
                digest: pair
                for digest, pair in self._model_hash_index.items()
                if pair[1] != experiment_id
            }

    def governed_experiment(self, model_id: str) -> GovernedExperiment | None:
        """The governed experiment that fitted ``model_id``, or ``None`` for other models.

        Found through the experiment ledgers, which record each fit's model id.
        """
        from autoxgb.governance.experiment import experiment_for_model

        return experiment_for_model(self, model_id)

    def _scoring_guard(
        self, model_id: str, frame: pd.DataFrame, *, labelled: bool, source: str
    ) -> Callable[[], None]:
        """Apply a governed model's holdout seal; call the result after scoring succeeds.

        Raises ``HoldoutSealedError`` for labelled scoring of sealed rows. Models
        trained outside a governed experiment get a no-op.
        """
        experiment = self.governed_experiment(model_id)
        if experiment is None:
            return _nothing_to_record
        return experiment.check_scoring(model_id, frame, labelled=labelled, source=source)

    def load_trainer(self, model_id: str) -> AutoXGBTrainer:
        return AutoXGBTrainer.load(self._model_dir(model_id) / "model.pkl")

    def _model_dir(self, model_id: str) -> Path:
        if not model_id or "/" in model_id or "\\" in model_id or model_id.startswith("."):
            raise WorkspaceError(f"Invalid model id: {model_id!r}")
        d = self.models_dir / model_id
        if not (d / "meta.json").exists():
            raise WorkspaceError(f"Unknown model id: {model_id!r}")
        return d

    # ------------------------------------------------------- predict/explain

    def _features_for(self, meta: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
        X = df.drop(columns=[meta["target"]], errors="ignore")
        missing = [c for c in meta["input_columns"] if c not in X.columns]
        if missing:
            raise WorkspaceError(f"Input is missing columns the model was trained on: {missing}")
        X = X[meta["input_columns"]]
        if meta.get("template"):
            X = _get_template(meta["template"]).engineer_features(X)
        return X

    def compare(
        self,
        champion: str,
        challenger: str,
        path: str | Path,
        *,
        target: str,
        time_column: str | None = None,
        benchmark_train: str | Path | None = None,
    ) -> dict[str, Any]:
        """Compare two workspace classifiers on the same labelled holdout."""
        from functools import partial

        from autoxgb.reporting.inventory import comparison_summary
        from autoxgb.validation.comparison import Classifier, compare_models

        def classifier(model_id: str) -> Classifier:
            meta = self.get_model(model_id)
            if meta["target"] != target:
                raise WorkspaceError(f"Expected a model trained on target {target!r}")
            return Classifier(self.load_trainer(model_id), partial(self._features_for, meta))

        frame = self.load_data(path)
        model_ids = dict.fromkeys([champion, challenger])
        records = [
            self._scoring_guard(model_id, frame, labelled=True, source="compare_models")
            for model_id in model_ids
        ]
        benchmark = self.load_data(benchmark_train) if benchmark_train is not None else None
        if benchmark is not None:
            # Fitting the logistic benchmark also consumes labels. Apply both
            # models' seals before any predictions or fitting take place.
            records.extend(
                self._scoring_guard(
                    model_id, benchmark, labelled=True, source="compare_models_benchmark_train"
                )
                for model_id in model_ids
            )
        report = compare_models(
            classifier(champion),
            classifier(challenger),
            frame,
            target=target,
            time_column=time_column,
            benchmark_train=benchmark,
        )
        self._save_evidence(
            champion,
            f"comparison-{challenger}.json",
            comparison_summary(challenger, report),
        )
        for record in records:
            record()
        return report

    def monitor(self, model_id: str, path: str | Path) -> dict[str, Any]:
        """Compare a full batch with the development sample, without requiring outcomes."""
        meta = self.get_model(model_id)
        frame = self.load_data(path)
        record = self._scoring_guard(model_id, frame, labelled=False, source="check_stability")
        X = self._features_for(meta, frame)
        report = self.load_trainer(model_id).monitor(X)
        self._save_evidence(
            model_id,
            "monitoring.json",
            {
                "development_rows": report["development_rows"],
                "current_rows": report["current_rows"],
                # Score names can contain class labels. Retain only the ordered PSI values.
                "scores": list(report["scores"].values()),
                "features": report["features"],
                "thresholds": report["thresholds"],
            },
        )
        record()
        return report

    def predict(
        self,
        model_id: str,
        data_path: str | Path | None = None,
        records: list[dict[str, Any]] | None = None,
        max_rows: int = 100,
        id_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Predict for a file or inline records.

        With ``id_columns``, ``records`` in the result pairs each returned prediction
        with those columns of its input row.
        """
        max_rows = _require_positive_int("max_rows", max_rows)
        meta = self.get_model(model_id)
        if (data_path is None) == (records is None):
            raise WorkspaceError("Provide exactly one of data_path or records")
        df = self.load_data(data_path) if data_path is not None else pd.DataFrame(records)
        ids = None
        if id_columns:
            source = self.resolve_data_path(data_path) if data_path is not None else None
            ids = read_id_columns(df, id_columns, source)
        record = self._scoring_guard(model_id, df, labelled=False, source="predict")
        X = self._features_for(meta, df)
        trainer = self.load_trainer(model_id)
        preds, proba = predict_with_probabilities(trainer, X)
        out: dict[str, Any] = {
            "model_id": model_id,
            "n_rows": int(len(X)),
            "truncated": bool(len(X) > max_rows),
            "predictions": _jsonable(list(preds[:max_rows])),
        }
        if proba is not None:
            assert trainer.classes_ is not None  # set for classification by fit()
            proba = np.round(proba[:max_rows], 6)
            out["classes"] = _jsonable(list(trainer.classes_))
            out["probabilities"] = _jsonable(proba)
        if ids is not None:
            keyed = keyed_predictions(trainer, ids.head(max_rows), preds[:max_rows], proba)
            keyed = keyed.astype(object).where(keyed.notna(), None)
            out["records"] = _jsonable(keyed.to_dict("records"))
        record()
        return out

    def explain(
        self,
        model_id: str,
        data_path: str | Path | None = None,
        top_k: int = 10,
        row_index: int | None = None,
        n_samples: int = 500,
    ) -> dict[str, Any]:
        """Global SHAP importance (mean |SHAP|), optionally a single-row breakdown."""
        top_k = _require_positive_int("top_k", top_k)
        n_samples = _require_positive_int("n_samples", n_samples)
        meta = self.get_model(model_id)
        if data_path is None:
            if row_index is not None:
                raise WorkspaceError("row_index needs data_path")
            return {
                "model_id": model_id,
                "source": "computed at training time on the held-out set",
                "top_features": (meta.get("shap_importance") or [])[:top_k],
            }
        trainer = self.load_trainer(model_id)
        df = self.load_data(data_path)
        record = self._scoring_guard(model_id, df, labelled=False, source="explain_model")
        X = self._features_for(meta, df)
        assert trainer.preprocessor is not None  # set by fit(), restored by load()
        X_enc = trainer.preprocessor.transform(X)

        from autoxgb.explainability.shap_analyzer import SHAPAnalyzer

        sample = X_enc if len(X_enc) <= n_samples else X_enc.sample(n=n_samples, random_state=0)
        analyzer = SHAPAnalyzer(trainer.model).fit(sample)
        analyzer.explain(sample)
        imp = analyzer.get_feature_importance().head(top_k)
        out: dict[str, Any] = {
            "model_id": model_id,
            "source": f"mean |SHAP| over {len(sample)} rows of {Path(data_path).name}",
            "top_features": [
                {"feature": r.feature, "mean_abs_shap": float(r.importance)}  # type: ignore[arg-type]  # pandas-stubs: itertuples fields are Scalar
                for r in imp.itertuples()
            ],
        }
        if row_index is not None:
            if not 0 <= row_index < len(X_enc):
                raise WorkspaceError(f"row_index out of range (0..{len(X_enc) - 1})")
            row = X_enc.iloc[[row_index]]
            vals = analyzer.explain(row)[0]
            order = np.argsort(-np.abs(vals))[:top_k]
            out["row"] = {
                "row_index": row_index,
                "base_value": float(np.ravel(analyzer.base_values)[0]),  # type: ignore[arg-type]  # set by explain() above
                "contributions": [
                    {
                        "feature": row.columns[i],
                        "value": _jsonable(row.iloc[0, i]),
                        "shap": float(vals[i]),
                    }
                    for i in order
                ],
            }
        record()
        return _jsonable(out)

    def reason_codes(
        self,
        model_id: str,
        data_path: str | Path,
        max_reasons: int = 4,
        codes: str | Path | dict[str, Any] | None = None,
        n_samples: int = 500,
    ) -> dict[str, Any]:
        """Principal adverse-action reasons per row: SHAP folded to input columns,
        adverse contributions only, optionally mapped via a YAML/CSV reason-code table."""
        max_reasons = _require_positive_int("max_reasons", max_reasons)
        n_samples = _require_positive_int("n_samples", n_samples)
        if codes is not None and not isinstance(codes, Mapping):
            codes = self.resolve_reason_code_path(codes)
        meta = self.get_model(model_id)
        trainer = self.load_trainer(model_id)
        df = self.load_data(data_path)
        record = self._scoring_guard(model_id, df, labelled=False, source="adverse_action_reasons")
        X = self._features_for(meta, df)

        from autoxgb.explainability.reason_codes import compute_reason_codes

        try:
            out = compute_reason_codes(
                trainer,
                X,
                max_reasons=max_reasons,
                codes=codes,
                n_background=n_samples,
            )
        except ValueError as exc:
            raise WorkspaceError(str(exc)) from exc
        out["model_id"] = model_id
        record()
        return _jsonable(out)

    def _shap_importance(
        self, trainer: AutoXGBTrainer, X: pd.DataFrame, top_k: int = 20
    ) -> list[dict[str, Any]]:
        try:
            from autoxgb.explainability.shap_analyzer import SHAPAnalyzer

            X_eval = trainer.holdout_features_ if trainer.holdout_features_ is not None else X
            assert trainer.preprocessor is not None  # set by fit()
            X_enc = trainer.preprocessor.transform(X_eval)
            if len(X_enc) > 500:
                X_enc = X_enc.sample(n=500, random_state=0)
            analyzer = SHAPAnalyzer(trainer.model).fit(X_enc)
            analyzer.explain(X_enc)
            imp = analyzer.get_feature_importance().head(top_k)
            return [
                {"feature": r.feature, "mean_abs_shap": round(float(r.importance), 6)}  # type: ignore[arg-type]  # pandas-stubs: itertuples fields are Scalar
                for r in imp.itertuples()
            ]
        except Exception as exc:  # SHAP is best-effort; never fail a training run on it
            return [{"error": f"SHAP unavailable: {exc}"}]

    # ------------------------------------------------------------ model card

    def model_card(
        self,
        model_id: str,
        intended_use: list[str] | None = None,
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate and save Markdown and JSON cards from the stored training record."""
        path = self._model_dir(model_id) / "model_card.md"
        text = self._render_model_card(
            model_id,
            intended_use,
            limitations,
            json_path=path.with_suffix(".json"),
            standalone_development=self.governed_experiment(model_id) is not None,
        )
        path.write_text(text, encoding="utf-8")
        self._refresh_artefact(model_id)
        return {"model_id": model_id, "path": str(path), "markdown": text}

    def _render_model_card(
        self,
        model_id: str,
        intended_use: list[str] | None,
        limitations: list[str] | None,
        *,
        development_note: str | None = None,
        json_path: Path | None = None,
        governance: dict[str, Any] | None = None,
        standalone_development: bool = False,
    ) -> str:
        """Render without overwriting the standalone card when an experiment calls us."""
        from autoxgb.reporting.model_card import ModelCardGenerator

        meta = self.get_model(model_id)
        val = meta.get("validation") or {}
        card = ModelCardGenerator(
            model_name=meta["name"],
            model_version=meta["model_id"],
            model_type="XGBoost (AutoXGBoost)",
            task_type=meta["task"],
            model_format=meta.get("model_format"),
        )
        card.target = meta["target"]
        card.template = meta.get("template")
        model_path = self._model_dir(model_id) / "model.pkl"
        if model_path.exists():
            with model_path.open("rb") as model_file:
                card.model_sha256 = hashlib.file_digest(model_file, "sha256").hexdigest()
        card.add_training_details(
            n_samples=meta["n_rows"],
            training_duration=meta.get("training_seconds"),
            validation_strategy=val.get("description", val.get("strategy", "holdout")),
            validation_info=val,
            manifest=meta.get("manifest"),
            test_size=val.get("test_size", 0.2),
        )
        card.add_performance_metrics(
            meta.get("metrics") or {}, dataset=val.get("holdout_label", "holdout")
        )
        if meta.get("template_metrics"):
            card.add_performance_metrics(
                meta["template_metrics"],
                dataset=(
                    f"{val.get('holdout_label', 'holdout')}, "
                    f"headline metrics of template `{meta['template']}`"
                ),
            )
        wf = meta.get("walk_forward")
        if wf:
            card.add_performance_metrics(
                {f"{k} (mean over {wf['n_splits']} folds)": v for k, v in wf["mean"].items()}
                | {f"{k} (std)": v for k, v in wf["std"].items()},
                dataset=(
                    "purged k-fold" if val.get("strategy") == "purged_kfold" else "walk-forward"
                ),
            )
        if meta.get("gains_table"):
            card.add_gains_table(meta["gains_table"], positive_class=meta["classes"][1])
        shap_imp = [s for s in meta.get("shap_importance") or [] if "feature" in s]
        card.add_feature_info(
            feature_names=meta["input_columns"],
            time_column=meta.get("time_column"),
            encoded_feature_count=meta["n_features"],
            monotone_constraints=meta.get("monotone_constraints"),
            feature_importance={s["feature"]: s["mean_abs_shap"] for s in shap_imp},
        )
        steps = [
            "Missing-value imputation, categorical encoding and scaling (AutoEncoder)",
        ]
        if meta.get("template"):
            steps.insert(0, f"Domain feature engineering: template `{meta['template']}`")
        if meta.get("time_column"):
            steps.append(
                f"Rows ordered by `{meta['time_column']}`; time column excluded from features"
            )
        card.add_preprocessing_steps(steps)
        card.add_hyperparameters(meta.get("best_params") or {})
        if meta.get("template") == MARKET_TEMPLATE:
            intended_use = [RESEARCH_NOTICE, *(intended_use or [])]
        card.add_intended_use(
            intended_use
            or [
                f"Decision support for predicting `{meta['target']}` on data drawn from the same "
                "population and period as the training set.",
                "Outputs should be reviewed by a qualified person; this model does not make decisions.",
            ]
        )
        default_limits = [
            "Performance was measured on the validation scheme described above only; "
            "it is not a guarantee of future performance.",
            "Re-validate after any change in data source, population or market regime.",
        ]
        if meta.get("time_column") is None:
            default_limits.append(
                "Validation used a random holdout. If rows are time-ordered, retrain with "
                "`time_column` set to get an out-of-time estimate."
            )
        card.add_limitations(limitations or default_limits)
        card.add_ethical_considerations(
            [
                "Check features for protected attributes or close proxies before use in "
                "credit or other regulated decisions (see `autoxgb.reporting.BiasAnalyzer`).",
                "SHAP values explain the model, not the underlying causal process.",
            ]
        )
        groups = self._model_dir(model_id) / "model_card.groups.md"
        if groups.exists():
            card.add_bias_metrics({"summary": groups.read_text(encoding="utf-8")})
        intervals = self._model_dir(model_id) / "model_card.intervals.json"
        if intervals.exists():
            card.holdout_intervals = json.loads(intervals.read_text(encoding="utf-8"))

        def render() -> str:
            text = card.generate()
            if shap_imp:
                text = text.replace(
                    "### Top 10 Most Important Features",
                    "### Top 10 Most Important Features (mean |SHAP| on held-out data)",
                )
            return text

        def write_json(path: Path, evidence: dict[str, Any] | None = None) -> None:
            path.write_text(
                json.dumps(_jsonable(card.to_dict(evidence)), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        if development_note:
            # Preserve the legacy standalone Markdown wording for governed models.
            path = self._model_dir(model_id) / "model_card.md"
            if not path.exists():
                path.write_text(render(), encoding="utf-8")
                card.development_note = development_note
                write_json(path.with_suffix(".json"))
        card.development_note = development_note
        text = render()
        if json_path is not None:
            if standalone_development:
                # Label the JSON evidence accurately without changing legacy Markdown.
                card.development_note = "Development results only; not the out-of-time holdout."
            write_json(json_path, governance)
        return text


def scoring_guard_for_file(
    model_path: str | Path, frame: pd.DataFrame, *, labelled: bool, source: str
) -> Callable[[], None]:
    """Apply the holdout seal to a model given by file, including copies outside the workspace.

    A ``model.pkl`` inside ``AUTOXGB_HOME/models/<id>/`` is looked up directly by model id.
    Any other readable file is matched by its SHA-256 fingerprint against governed fit
    ledger entries so copied governed models remain subject to their experiment's seal.
    """
    path = Path(model_path).expanduser().resolve()
    root = _default_root()
    folder = path.parent
    if (
        path.name == "model.pkl"
        and folder.parent == root / "models"
        and (folder / "meta.json").exists()
    ):
        return Workspace(root)._scoring_guard(folder.name, frame, labelled=labelled, source=source)
    if not path.is_file() or not (root / "experiments").is_dir():
        return _nothing_to_record
    from autoxgb.governance.experiment import _file_sha256, experiment_for_model_hash

    match = experiment_for_model_hash(Workspace(root), _file_sha256(path))
    if match is None:
        return _nothing_to_record
    model_id, experiment = match
    return experiment.check_scoring(model_id, frame, labelled=labelled, source=source)


def predict_with_probabilities(
    trainer: AutoXGBTrainer, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray | None]:
    """Predictions, and class probabilities for a classifier.

    A model with an operating point is cut at its own threshold instead of 0.5.
    """
    if trainer.task != "classification":
        return trainer.predict(X), None
    proba = trainer.predict_proba(X)
    if point := trainer.validation_info.get("operating_point"):
        assert trainer.classes_ is not None
        flagged = proba[:, 1].astype(float) >= point["threshold"]
        return trainer.classes_[flagged.astype(int)], proba
    return trainer.predict(X), proba


def read_id_columns(
    frame: pd.DataFrame, id_columns: list[str], path: Path | None = None
) -> pd.DataFrame:
    """Return the id columns of ``frame`` with the values they have in ``path``.

    Reading a CSV can change an id: ``00123`` becomes 123 and ``NA`` becomes missing.
    Such a column is returned as the text in the file.
    """
    missing = [c for c in id_columns if c not in frame.columns]
    if missing:
        raise WorkspaceError(f"Id columns not found: {missing}; columns: {list(frame.columns)}")
    if len(set(id_columns)) != len(id_columns):
        raise WorkspaceError(f"Id columns are repeated: {id_columns}")
    ids = frame[id_columns].reset_index(drop=True)
    if path is not None and path.suffix.lower() == ".csv":
        text = pd.read_csv(path, usecols=id_columns, dtype=str, keep_default_na=False)
        for column in id_columns:
            if not (ids[column].astype(str) == text[column]).all():
                ids[column] = text[column]
    return ids


def keyed_predictions(
    trainer: AutoXGBTrainer,
    ids: pd.DataFrame,
    predictions: np.ndarray,
    probabilities: np.ndarray | None,
) -> pd.DataFrame:
    """One row per prediction: the id columns, ``prediction`` and ``probability_<class>``."""
    scores: dict[str, Any] = {"prediction": predictions}
    if probabilities is not None:
        assert trainer.classes_ is not None
        for i, label in enumerate(trainer.classes_):
            scores[f"probability_{label}"] = probabilities[:, i]
    clash = [c for c in ids.columns if c in scores or c == "model_sha256"]
    if clash:
        raise WorkspaceError(f"Id columns have the same name as an output column: {clash}")
    return pd.concat([ids, pd.DataFrame(scores, index=ids.index)], axis=1)


def _get_template(name: str):
    from autoxgb.templates import get_registry

    registry = get_registry()
    if name not in registry.list_templates():
        raise WorkspaceError(f"Unknown template {name!r}; available: {registry.list_templates()}")
    return registry.get_template(name)


def list_templates() -> list[dict[str, Any]]:
    from autoxgb.templates import get_registry

    registry = get_registry()
    out = []
    for name in registry.list_templates():
        t = registry.get_template(name)
        out.append(
            {
                "name": name,
                "domain": t.domain,
                "use_case": t.use_case,
                "description": t.description,
                "required_features": t.required_features,
                "optional_features": t.optional_features,
                "sensitive_columns": t.sensitive_columns,
                "evaluation_metrics": t.evaluation_metrics,
                "alert_budget": t.alert_budget,
            }
        )
    return out


def _looks_like_time(series: pd.Series, name: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    import re

    tokens = set(re.split(r"[^a-z0-9]+|_", name.lower()))
    if not tokens & {
        "date",
        "time",
        "timestamp",
        "datetime",
        "period",
        "month",
        "year",
        "week",
        "day",
        "dt",
        "ts",
    }:
        return False
    if pd.api.types.is_numeric_dtype(series):
        # Integer years, yyyymmdd stamps or epoch seconds; not small codes like -1/+1.
        return bool(pd.api.types.is_integer_dtype(series) and series.dropna().min() >= 1000)
    sample = series.dropna().astype(str).head(20)
    if sample.empty:
        return False
    parsed = _parse_mixed_datetimes(sample)
    return bool(parsed.notna().mean() > 0.8)


def _parse_mixed_datetimes(values: pd.Series) -> pd.Series:
    """Parse mixed date formats, normalising only values with mixed timezones."""
    try:
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    except ValueError as error:
        if "Mixed timezones detected" not in str(error):
            raise
        parsed = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        parsed = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
    return parsed


def _time_column_stats(series: pd.Series) -> dict[str, Any]:
    """Summarise the full column, including values missed by the detection sample."""
    if pd.api.types.is_integer_dtype(series):
        # Never let pandas silently interpret years and YYYYMMDD as epoch nanoseconds.
        text = series.astype("string")
        widths = text.str.len()
        calendar = text.where(widths.isin([4, 8]))
        parsed = pd.to_datetime(calendar, format="mixed", errors="coerce")
        epoch = widths.isin([9, 10])
        parsed.loc[epoch] = pd.to_datetime(series[epoch], unit="s", errors="coerce")
    elif pd.api.types.is_datetime64_any_dtype(series):
        parsed = series
    else:
        # Do not let the parser fill in today's date for times or relative strings.
        # Ignore clock fragments, fractions and offsets when looking for a year.
        text = series.astype("string")
        month = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
        clock = (
            r"(?i)(?<![0-9])(?:[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?(?:[.,][0-9]+)?"
            r"(?:[ 	]*(?:am|pm)\b)?|[0-9]{1,2}[ 	]*(?:am|pm)\b)"
            rf"(?:[ 	]*(?:(?!{month}[ 	]*[+-])[A-Z]{{1,5}}[ 	]*)?"
            r"[+-][0-9]{2}(?::?[0-9]{2})?(?![0-9]))?"
        )
        date_part = text.str.replace(clock, "", regex=True)
        compact = date_part.str.contains(r"(?<![0-9])[0-9]{8}(?![0-9])", na=False).to_numpy(
            dtype=bool
        )
        has_year = compact | date_part.str.contains(
            r"(?<![0-9])[0-9]{4}(?![0-9])", na=False
        ).to_numpy(dtype=bool)
        numbers = (
            date_part.str.count(r"(?<![0-9])[0-9]{1,2}(?![0-9])").fillna(0).to_numpy(dtype=np.int64)
        )
        named_month = date_part.str.contains(rf"(?i)\b{month}\b", na=False).to_numpy(dtype=bool)
        # A clock plus a year or year-month can still make pandas use today's day.
        complete = compact | (numbers >= 2) | (named_month & (numbers >= 1))
        same_text = date_part.eq(text).fillna(False).to_numpy(dtype=bool)
        text = text.where(has_year & (same_text | complete))
        parsed = _parse_mixed_datetimes(text)

    valid = parsed.dropna().sort_values()
    stats: dict[str, Any] = dict.fromkeys(("min", "max", "p75", "p80"))
    if not valid.empty:
        ticks = valid.astype("int64").to_numpy()
        for key, percentile in (("p75", 75), ("p80", 80)):
            index, remainder = divmod((len(ticks) - 1) * percentile, 100)
            value = int(ticks[index])
            if remainder:
                # A date range can exceed int64 even when both endpoints fit.
                value += (int(ticks[index + 1]) - value) * remainder // 100
            stats[key] = pd.Timestamp(value, unit=valid.dt.unit, tz=valid.dt.tz)
        stats.update(min=valid.iloc[0], max=valid.iloc[-1])
    stats["unparseable_count"] = len(series) - len(valid)
    return stats
