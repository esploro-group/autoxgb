"""Main training class for AutoXGBoost."""

import json
import pickle
import warnings
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union, cast

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import Booster, XGBClassifier, XGBRegressor
from xgboost.core import XGBoostError

from autoxgb._model_files import read_model, write_model
from autoxgb.preprocessing.encoder import AutoEncoder
from autoxgb.training.early_stopping import record_tree_counts, stopping_split
from autoxgb.training.manifest import training_manifest, warn_on_version_change
from autoxgb.training.optimizer import HyperparameterOptimizer
from autoxgb.validation.evaluator import ModelEvaluator
from autoxgb.validation.overfitting import backtest_overfitting
from autoxgb.validation.splitter import (
    PurgedKFold,
    TimeSeriesSplitter,
    duration_train_end,
    exclude_test_entities,
    gap_timestamps,
    parse_gap,
    period_offsets,
)

_SUMMARY_KEYS = {
    "classification": ["accuracy", "precision", "recall", "f1_score", "roc_auc", "log_loss"],
    "regression": ["rmse", "mae", "r2_score", "mape"],
}

_VALID_METRICS = {
    "classification": ["accuracy", "precision", "recall", "f1_score", "roc_auc", "log_loss"],
    "regression": ["mae", "mse", "rmse", "r2_score", "mape"],
}


def _fmt_time(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


# Import temporal components
try:
    from autoxgb.temporal.forecasting import TemporalForecaster
    from autoxgb.temporal.metrics import TemporalMetrics
    from autoxgb.temporal.validation import WalkForwardValidator

    TEMPORAL_AVAILABLE = True
except ImportError:
    TEMPORAL_AVAILABLE = False


class AutoXGBTrainer:
    """
    Automated XGBoost trainer with preprocessing and optimization.

    With a time column, reserve the most recent test_size fraction as the
    final holdout. Tuning on earlier data uses expanding walk-forward folds
    by default. Opt-in purged k-fold can train on both sides of a test block.
    Preprocessing is re-fitted inside every fold.

    Example:
        >>> trainer = AutoXGBTrainer(task='classification')
        >>> trainer.fit(X_train, y_train)
        >>> predictions = trainer.predict(X_test)

        >>> # time-ordered data: walk-forward tuning + out-of-time holdout
        >>> trainer = AutoXGBTrainer(task='classification', time_column='date', n_splits=5)
        >>> trainer.fit(X, y)
        >>> trainer.walk_forward_results['mean']
    """

    def __init__(
        self,
        task: str = "auto",
        n_trials: int = 100,
        time_column: Optional[str] = None,
        random_seed: int = 42,
        n_splits: int = 5,
        gap: int | str = 0,
        metric: Optional[str] = None,
        split_by: str = "row",
        entity_column: Optional[str] = None,
        cv: str = "walk_forward",
        label_horizon: int = 0,
        embargo: int = 0,
        pruning: bool = False,
        n_jobs: Optional[int] = None,
        device: Optional[str] = None,
        optuna_jobs: int = 1,
        early_stopping_rounds: int | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the AutoXGBTrainer.

        Args:
            task: Task type - 'classification', 'regression', 'forecasting', or 'auto'
            n_trials: Number of Optuna optimization trials
            time_column: Column that orders rows for time-based validation. It must
                be present in X unless an explicit validation set is supplied.
            random_seed: Random seed for reproducibility
            n_splits: Number of tuning folds
            cv: "walk_forward" (past only) or "purged_kfold" (can train on later rows)
            label_horizon: Fixed length of each closed label window in split units
            embargo: Additional units skipped after the last test label ends
            gap: Rows or observed periods to skip, or an elapsed duration such as
                "1D" with a time_column. Applies to walk-forward folds and the holdout.
                With purged k-fold the holdout also respects the label horizon.
            metric: Metric to optimise. Classification: 'f1_score' (default),
                'roc_auc', 'accuracy', 'precision', 'recall', 'log_loss'.
                Regression: 'rmse' (default), 'mae', 'mse', 'r2_score', 'mape'.
                An unknown name raises ValueError in fit(), before training.
            split_by: "row" (default) or "period". The latter keeps equal timestamps
                together and counts integer gaps and the holdout fraction in observed periods.
            entity_column: With time_column, exclude training rows whose ID occurs in
                the following test window. The ID is never used as a feature.
            pruning: Allow Optuna to stop weak trials after at least half the folds.
            n_jobs: XGBoost threads per model. None keeps the XGBoost default.
            device: XGBoost device ("cpu" or "cuda"). None keeps the default.
            optuna_jobs: Concurrent Optuna trials, independent of XGBoost threads.
            early_stopping_rounds: Optional patience for choosing the tree count on
                a trailing slice inside each walk-forward training window.
            **kwargs: Additional parameters (kept for backwards compatibility)
        """
        self.task = task
        self.n_trials = n_trials
        self.time_column = time_column
        self.random_seed = random_seed
        self.n_splits = n_splits
        self.gap = gap
        self.split_by = split_by
        self.entity_column = entity_column
        self.cv = cv
        self.label_horizon = label_horizon
        self.embargo = embargo
        self.pruning = pruning
        self.n_jobs = n_jobs
        self.device = device
        self.optuna_jobs = optuna_jobs
        self.early_stopping_rounds = early_stopping_rounds
        self.metric = metric
        self.kwargs = kwargs

        self.model: Optional[Union[XGBClassifier, XGBRegressor]] = None
        self.preprocessor: Optional[AutoEncoder] = None
        self.feature_names: Optional[list[str]] = None
        self.best_params: Optional[Dict[str, Any]] = None
        self.training_metrics: Optional[Dict[str, float]] = None
        self.manifest: dict[str, Any] | None = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.classes_: Optional[np.ndarray] = None
        self.walk_forward_results: Optional[Dict[str, Any]] = None
        self.validation_info: Dict[str, Any] = {}
        self.optimisation_metric: Optional[str] = None
        # Held-out rows (raw features) kept in memory only, for SHAP after fit.
        self.holdout_features_: Optional[pd.DataFrame] = None

        # Temporal forecasting components (Stage 5)
        self.temporal_forecaster: Optional[Any] = None
        self.is_temporal: bool = task == "forecasting"

    def _detect_task(self, y: Union[pd.Series, np.ndarray]) -> str:
        """Auto-detect task type from target variable."""
        y_vals = cast(np.ndarray, y.values) if isinstance(y, pd.Series) else np.asarray(y)
        if y_vals.dtype == object or y_vals.dtype == bool:
            return "classification"
        unique_vals = np.unique(y_vals)
        if len(unique_vals) <= 20 and np.all(y_vals == y_vals.astype(int)):
            return "classification"
        return "regression"

    # ------------------------------------------------------------------ helpers

    _MAXIMISE = {"f1_score", "roc_auc", "accuracy", "precision", "recall", "r2_score"}

    def _score(self, task: str, metrics: Dict[str, float]) -> float:
        """Turn a metrics dict into a value to maximise."""
        name = self.optimisation_metric
        value = metrics.get(name) if name is not None else None
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return float("-inf")
        return float(value) if name in self._MAXIMISE else -float(value)

    def _resource_params(self) -> Dict[str, Any]:
        """Validate training resources once, before starting the study."""
        for name, jobs in (("n_jobs", self.n_jobs), ("optuna_jobs", self.optuna_jobs)):
            if jobs is not None and jobs != -1 and jobs < 1:
                raise ValueError(f"{name} must be positive or -1")
        if self.n_jobs not in (None, 1) and self.optuna_jobs != 1:
            warnings.warn(
                "Parallel Optuna trials with multithreaded XGBoost can oversubscribe CPU cores. "
                "Set n_jobs=1 or optuna_jobs=1.",
                stacklevel=3,
            )
        if self.device not in (None, "cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        if self.device == "cuda":
            # XGBoost can silently fall back to CPU even in a CUDA-enabled build.
            try:
                probe = Booster(params={"num_feature": 1, "device": "cuda", "verbosity": 0})
                resolved = json.loads(probe.save_config())["learner"]["generic_param"]["device"]
            except XGBoostError as exc:
                raise ValueError("XGBoost could not initialise CUDA") from exc
            if not resolved.startswith("cuda"):
                raise ValueError("CUDA is unavailable to XGBoost. Use device='cpu' instead.")
        params: Dict[str, Any] = {}
        if self.n_jobs is not None:
            params["n_jobs"] = self.n_jobs
        if self.device is not None:
            params["device"] = self.device
        return params

    def _make_model(self, task: str, params: Dict[str, Any], n_classes: int):
        params = dict(params)
        if task == "classification":
            if n_classes > 2:
                params["objective"] = "multi:softprob"
                params["eval_metric"] = "mlogloss"
            return XGBClassifier(**params)
        return XGBRegressor(**params)

    def _evaluate(
        self, task: str, model, X_enc: pd.DataFrame, y_enc: np.ndarray
    ) -> Dict[str, float]:
        evaluator = ModelEvaluator(task=task)
        y_pred = model.predict(X_enc)
        if task == "classification":
            proba = model.predict_proba(X_enc)
            metrics = evaluator.evaluate(y_enc, y_pred, proba)
            try:
                from sklearn.metrics import log_loss

                metrics["log_loss"] = float(
                    log_loss(y_enc, proba, labels=list(range(proba.shape[1])))
                )
            except ValueError:
                pass
            return metrics
        return evaluator.evaluate(y_enc, y_pred)

    def validation_summary(self) -> Dict[str, Any]:
        """Describe how the reported metrics were produced (for model cards / UIs)."""
        return dict(self.validation_info)

    # --------------------------------------------------------------------- fit

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        validation_data: Optional[tuple] = None,
        test_size: float = 0.2,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> "AutoXGBTrainer":
        """
        Fit the model with automated preprocessing and hyperparameter optimization.

        Args:
            X: Training features. If ``time_column`` is set for time-based
                validation, it must be present and is used only for ordering.
            y: Training target
            validation_data: Optional (X_val, y_val) tuple (disables walk-forward)
            test_size: Fraction of rows or periods held out (the most recent when
                ``time_column`` is set, a random sample otherwise)
            progress_callback: Called after every Optuna trial with a dict
                ``{"trial", "n_trials", "best_value", "metric", "duration_seconds"}``

        Returns:
            self: Fitted trainer instance
        """
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        time_aware = validation_data is None and self.time_column is not None
        if self.split_by not in ("row", "period"):
            raise ValueError("split_by must be 'row' or 'period'")
        if self.split_by == "period" and validation_data is None and self.time_column is None:
            raise ValueError("split_by='period' requires a time_column")
        if self.pruning and (not time_aware or self.n_splits < 2):
            raise ValueError(
                "pruning requires a time_column, at least two folds and no validation_data"
            )
        patience = self.early_stopping_rounds
        if patience is not None:
            if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
                raise ValueError("early_stopping_rounds must be a positive integer")
            if not time_aware or self.cv != "walk_forward" or self.n_splits < 2:
                raise ValueError(
                    "early_stopping_rounds requires walk-forward folds, a time_column "
                    "and no validation_data"
                )
        resources = self._resource_params()
        purged = None
        if self.cv == "purged_kfold":
            if not time_aware:
                raise ValueError("purged_kfold requires a time_column and no validation_data")
            purged = PurgedKFold(self.n_splits, self.label_horizon, self.embargo, self.split_by)
        elif self.cv != "walk_forward":
            raise ValueError("cv must be 'walk_forward' or 'purged_kfold'")
        elif self.label_horizon or self.embargo:
            raise ValueError("label_horizon and embargo require cv='purged_kfold'")
        if self.entity_column is not None:
            if not time_aware:
                raise ValueError("entity_column requires a time_column and no validation_data")
            if self.entity_column == self.time_column:
                raise ValueError("entity_column must differ from time_column")
            if self.entity_column not in X.columns:
                raise ValueError(f"entity_column {self.entity_column!r} not found")
            if X[self.entity_column].isna().any():
                raise ValueError("entity_column must not contain missing IDs")
        count_gap, duration = parse_gap(self.gap)
        if duration is not None and not time_aware:
            raise ValueError("A duration gap requires a time_column and no validation_data")
        if time_aware and self.time_column not in X.columns:
            raise ValueError(
                f"time_column {self.time_column!r} not found. Available columns: {list(X.columns)}"
            )

        if isinstance(y, np.ndarray):
            y = pd.Series(y, name="target")
        X = X.reset_index(drop=True)
        raw_features = X
        y = pd.Series(np.asarray(y), name=getattr(y, "name", "target"))

        task = self.task
        if task == "auto":
            task = self._detect_task(y)
            # Small samples of integer prices can look like class labels.
            if y.dtype.kind in "iuf" and self.metric in (*_VALID_METRICS["regression"], "r2"):
                task = "regression"
            self.task = task
        self.optimisation_metric = self.metric or (
            "f1_score" if task == "classification" else "rmse"
        )
        # "r2" was the old evaluator key, keep it working as an alias.
        if task == "regression" and self.optimisation_metric == "r2":
            self.optimisation_metric = "r2_score"
        valid_metrics = _VALID_METRICS.get(task)
        if valid_metrics is not None and self.optimisation_metric not in valid_metrics:
            raise ValueError(
                f"Unknown metric {self.optimisation_metric!r} for {task} task. "
                f"Valid metrics are: {', '.join(valid_metrics)}."
            )

        # Encode class labels to 0..k-1 (XGBoost requirement); keep originals.
        n_classes = 0
        if task == "classification":
            self.label_encoder = LabelEncoder().fit(y)
            self.classes_ = self.label_encoder.classes_
            n_classes = len(self.classes_)
            y_enc = pd.Series(self.label_encoder.transform(y), name=y.name)
        else:
            y_enc = y.astype(float)

        folds: List[tuple] = []

        if time_aware:
            t = X[self.time_column]
            if duration is not None:
                t_sorted = pd.Series(gap_timestamps(t))
            else:
                t_sorted = pd.to_datetime(t, errors="coerce") if t.dtype == object else t
                if t_sorted.isna().any():
                    t_sorted = t
            order = np.argsort(t_sorted.values, kind="stable")  # type: ignore[arg-type]  # pandas-stubs: .values may be an ExtensionArray
            X = X.iloc[order].reset_index(drop=True)
            y_enc = y_enc.iloc[order].reset_index(drop=True)
            times = t_sorted.iloc[order].reset_index(drop=True)
            X = X.drop(columns=[self.time_column])
            entities = X.pop(self.entity_column) if self.entity_column is not None else None
            if entities is not None and X.shape[1] == 0:
                raise ValueError("No features left after dropping time_column and entity_column")

            by_period = self.split_by == "period"
            offsets = period_offsets(times.to_numpy()) if by_period else None
            n = len(offsets) - 1 if offsets is not None else len(times)
            unit = "dates" if by_period else "rows"
            n_test = max(1, int(round(n * test_size)))
            test_start = n - n_test
            # Keep every label used for tuning or final training clear of the holdout.
            horizon = purged.label_horizon if purged is not None else 0
            train_end = test_start - max(count_gap, horizon)
            if train_end <= 0:
                raise ValueError(f"Not enough {unit} for the holdout, gap and label horizon")
            if offsets is not None:
                train_end, test_start = int(offsets[train_end]), int(offsets[test_start])
            if duration is not None:
                train_end = min(
                    train_end,
                    duration_train_end(pd.DatetimeIndex(times), test_start, duration, "holdout"),
                )
            X_train, y_train = X.iloc[:train_end], y_enc.iloc[:train_end]
            X_val, y_val = X.iloc[test_start:], y_enc.iloc[test_start:]
            groups = (
                times.iloc[:train_end].to_numpy() if by_period or duration is not None else None
            )
            removal_counts = []
            if purged is not None:
                for tr, te, removed in purged.split_with_counts(X_train, groups):
                    folds.append((tr, te))
                    removal_counts.append(removed)
            elif self.n_splits >= 2:
                splitter = TimeSeriesSplitter(
                    n_splits=self.n_splits, gap=self.gap, split_by=self.split_by
                )
                folds = list(splitter.split(X_train, groups=groups))
            gap_label = str(self.gap) if duration is not None else f"{self.gap} {unit}"
            mode = f"split by period: {n} dates, " if by_period else ""
            scheme = f"{len(folds)} expanding-window walk-forward folds for tuning, gap={gap_label}"
            if purged is not None:
                scheme = (
                    f"purged k-fold tuning ({len(folds)} folds, label_horizon={horizon}, "
                    f"embargo={purged.embargo} in {unit}), holdout gap={gap_label} "
                    "subject to the label horizon"
                )
            self.validation_info = {
                "strategy": self.cv,
                "description": (
                    f"Time-ordered by `{self.time_column}`: {mode}{scheme}, then an "
                    f"out-of-time holdout of the most recent {n_test} {unit}"
                ),
                "time_column": self.time_column,
                "split_by": self.split_by,
                "test_size": test_size,
                "gap": self.gap,
                "n_splits": len(folds),
                "train_period": [_fmt_time(times.iloc[0]), _fmt_time(times.iloc[train_end - 1])],
                "holdout_period": [_fmt_time(times.iloc[test_start]), _fmt_time(times.iloc[-1])],
                "holdout_label": "out-of-time holdout",
                "folds": [
                    {
                        "fold": i,
                        "train_rows": int(len(tr)),
                        "test_rows": int(len(te)),
                        "train_end": _fmt_time(times.iloc[tr[-1]]),
                        "test_start": _fmt_time(times.iloc[te[0]]),
                        "test_end": _fmt_time(times.iloc[te[-1]]),
                    }
                    for i, (tr, te) in enumerate(folds)
                ],
            }
            if purged is not None:
                self.validation_info.update(label_horizon=horizon, embargo=purged.embargo)
                for fold, removed in zip(
                    self.validation_info["folds"], removal_counts, strict=True
                ):
                    fold.update(removed)
            if by_period:
                self.validation_info["n_periods"] = n
            if entities is not None:
                # All indices refer to the original sorted frame. Filtering the holdout's
                # training prefix first would shift the folds and remove test observations.
                self.validation_info["entity_column"] = self.entity_column
                for i, (tr, te) in enumerate(folds):
                    kept, counts = exclude_test_entities(entities, tr, te, f"fold {i}")
                    folds[i] = kept, te
                    self.validation_info["folds"][i].update(
                        counts, train_rows=len(kept), train_end=_fmt_time(times.iloc[kept[-1]])
                    )
                kept, counts = exclude_test_entities(
                    entities, np.arange(train_end), np.arange(test_start, len(X)), "holdout"
                )
                X_train, y_train = X.iloc[kept], y_enc.iloc[kept]
                self.validation_info["holdout_exclusions"] = counts
                self.validation_info["train_period"] = [
                    _fmt_time(times.iloc[kept[0]]),
                    _fmt_time(times.iloc[kept[-1]]),
                ]
        elif validation_data is None:
            stratify = (
                y_enc if task == "classification" and y_enc.value_counts().min() >= 2 else None
            )
            try:
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y_enc, test_size=test_size, random_state=self.random_seed, stratify=stratify
                )
            except ValueError:
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y_enc, test_size=test_size, random_state=self.random_seed
                )
            self.validation_info = {
                "strategy": "random_holdout",
                "description": f"Random {'stratified ' if stratify is not None else ''}holdout ({test_size:.0%})",
                "test_size": test_size,
                "holdout_label": "holdout",
            }
        else:
            X_train, y_train = X, y_enc
            X_val, y_val = validation_data
            if isinstance(X_val, np.ndarray):
                X_val = pd.DataFrame(X_val, columns=X_train.columns)
            y_val = pd.Series(
                self.label_encoder.transform(np.asarray(y_val))
                if self.label_encoder is not None
                else np.asarray(y_val, dtype=float)
            )
            self.validation_info = {
                "strategy": "user_validation_set",
                "description": "User-supplied validation set",
                "holdout_label": "validation",
            }

        # Fit preprocessor on the training window only
        self.preprocessor = AutoEncoder()
        X_train_encoded = self.preprocessor.fit_transform(X_train, y_train)
        X_val_encoded = self.preprocessor.transform(X_val)
        self.feature_names = list(X_train_encoded.columns)

        # Pre-encode tuning folds once (preprocessor re-fitted per fold)
        fold_data = []
        for tr, te in folds:
            enc = AutoEncoder()
            Xtr = enc.fit_transform(X.iloc[tr], y_enc.iloc[tr])
            Xte = enc.transform(X.iloc[te])
            fold_data.append((Xtr, y_enc.iloc[tr], Xte, y_enc.iloc[te]))

        # Inner selectors need their own encoders, fitted before the validation slice.
        stopping_data = []
        if patience is not None:
            for (tr, _), info in zip(folds, self.validation_info["folds"], strict=True):
                stopping_data.append(
                    stopping_split(
                        X.iloc[tr],
                        y_enc.iloc[tr],
                        times.iloc[tr],
                        entities.iloc[tr] if entities is not None else None,
                        task=task,
                        split_by=self.split_by,
                        gap=self.gap,
                        info=info,
                    )
                )

        # Without walk-forward folds, tune on an inner split of the training rows
        # so the holdout that is reported is never used to choose hyperparameters.
        tune_data = (X_train_encoded, y_train, X_val_encoded, y_val)
        if not fold_data and self.validation_info.get("strategy") == "random_holdout":
            inner = self._inner_tuning_split(task, X_train, y_train)
            if inner is not None:
                tune_data = inner
                self.validation_info[
                    "description"
                ] += "; hyperparameters tuned on an inner 20% split of the training rows"
                self.validation_info["tuning"] = "inner_split"
            else:
                self.validation_info["description"] += (
                    "; too few rows for an inner tuning split, so hyperparameters were "
                    "tuned on the holdout and its metrics are optimistic"
                )
                self.validation_info["tuning"] = "holdout"

        warmup = (len(fold_data) + 1) // 2
        optimizer = HyperparameterOptimizer(
            n_trials=self.n_trials,
            n_jobs=self.optuna_jobs,
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=warmup) if self.pruning else None,
            random_seed=self.random_seed,
            direction="maximize",
        )

        def objective(trial):
            params = optimizer.get_default_search_space(trial, task)
            params.update(resources)
            if fold_data:
                scores = []
                by_fold: list[float | None] = [None] * len(fold_data)
                iterations: list[int | None] = [None] * len(fold_data)
                for step, (Xtr, ytr, Xte, yte) in enumerate(fold_data, start=1):
                    if task == "classification" and ytr.nunique() < 2:
                        continue
                    fold_params = params
                    if stopping_data and (split := stopping_data[step - 1]) is not None:
                        Xi, yi, Xv, yv = split
                        selector = self._make_model(
                            task, {**params, "early_stopping_rounds": patience}, n_classes
                        )
                        selector.fit(Xi, yi, eval_set=[(Xv, yv)], verbose=False)
                        iteration = int(selector.best_iteration)
                        iterations[step - 1] = iteration
                        fold_params = {**params, "n_estimators": iteration + 1}
                    # Refit from scratch on the full outer training window.
                    model = self._make_model(task, fold_params, n_classes)
                    model.fit(Xtr, ytr, verbose=False)
                    score = self._score(task, self._evaluate(task, model, Xte, yte.values))
                    if not np.isfinite(score):
                        continue
                    scores.append(score)
                    by_fold[step - 1] = score
                    if self.pruning:
                        trial.report(float(np.mean(scores)), step=step)
                        # Count scored folds, even when earlier folds were unusable.
                        # A fully evaluated trial should always compete for best.
                        if len(scores) >= warmup and step < len(fold_data) and trial.should_prune():
                            trial.set_user_attr("fold_scores", by_fold)
                            raise optuna.TrialPruned()
                trial.set_user_attr("fold_scores", by_fold)
                if stopping_data:
                    trial.set_user_attr("best_iterations", iterations)
                return float(np.mean(scores)) if scores else float("-inf")
            Xtr, ytr, Xte, yte = tune_data
            model = self._make_model(task, params, n_classes)
            model.fit(Xtr, ytr, verbose=False)
            return self._score(task, self._evaluate(task, model, Xte, yte.values))

        callbacks = []
        if progress_callback is not None:

            def _cb(study, trial):
                try:
                    best = study.best_value
                except ValueError:
                    best = None
                progress_callback(
                    {
                        "trial": trial.number + 1,
                        "duration_seconds": (
                            trial.duration.total_seconds() if trial.duration is not None else None
                        ),
                        "n_trials": self.n_trials,
                        "best_value": best,
                        "metric": self.optimisation_metric,
                    }
                )

            callbacks.append(_cb)

        best = optimizer.optimize(objective, callbacks=callbacks)
        if fold_data and self.cv == "walk_forward":
            assert optimizer.study is not None
            # Read in trial-number order, even if parallel trials finished out of order.
            rows = [
                {
                    "trial_id": t.number,
                    "state": t.state.name.lower(),
                    "scores": t.user_attrs["fold_scores"],
                }
                for t in optimizer.study.get_trials(deepcopy=False)
            ]
            value = optimizer.study.best_value
            if self.optimisation_metric not in self._MAXIMISE:
                value = -value
            self.validation_info.update(
                trial_scores=rows,
                tuning_metric=self.optimisation_metric,
                tuning_mean=value if np.isfinite(value) else None,
                pbo=backtest_overfitting(rows),
            )
        if self.pruning and optimizer.study is not None:
            self.validation_info["pruned_trials"] = len(
                optimizer.study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))
            )
        fixed: Dict[str, Any] = {"random_state": self.random_seed, "verbosity": 0, **resources}
        if task == "classification":
            fixed.update({"objective": "binary:logistic", "eval_metric": "logloss"})
        else:
            fixed.update({"objective": "reg:squarederror", "eval_metric": "rmse"})
        self.best_params = {**fixed, **best}

        if patience is not None:
            assert optimizer.study is not None
            self.best_params["n_estimators"] = record_tree_counts(
                self.validation_info,
                optimizer.study.best_trial.user_attrs["best_iterations"],
                self.best_params["n_estimators"],
                patience,
            )

        # Tuning fold metrics for the chosen parameters
        if fold_data:
            fold_metrics = []
            for i, (Xtr, ytr, Xte, yte) in enumerate(fold_data):
                if task == "classification" and ytr.nunique() < 2:
                    continue
                fold_params = self.best_params
                if patience is not None:
                    trees = self.validation_info["folds"][i]["n_estimators"]
                    fold_params = {**fold_params, "n_estimators": trees}
                model = self._make_model(task, fold_params, n_classes)
                model.fit(Xtr, ytr, verbose=False)
                m = self._evaluate(task, model, Xte, yte.values)
                fold_metrics.append({"fold": i, **{k: m[k] for k in _SUMMARY_KEYS[task] if k in m}})
            if fold_metrics:
                df_m = pd.DataFrame(fold_metrics).drop(columns=["fold"])
                self.walk_forward_results = {
                    "n_splits": len(fold_metrics),
                    "folds": fold_metrics,
                    "mean": {k: float(v) for k, v in df_m.mean().items()},
                    "std": {k: float(v) for k, v in df_m.std(ddof=0).items()},
                }

        # Final model on the full training window, evaluated on the holdout
        self.model = self._make_model(task, self.best_params, n_classes)
        self.model.fit(X_train_encoded, y_train)
        self.training_metrics = self._evaluate(task, self.model, X_val_encoded, y_val.values)
        self.holdout_features_ = X_val

        # Map the final training rows back to the original inputs, before label
        # encoding and removal of time/entity columns. Never fingerprint the holdout.
        positions = order[X_train.index] if time_aware else X_train.index
        frame = pd.concat([raw_features.iloc[positions], y.iloc[positions]], axis=1)
        self.manifest = training_manifest(
            frame, self.random_seed, self.validation_info.get("train_period")
        )

        return self

    def _inner_tuning_split(
        self, task: str, X_train: pd.DataFrame, y_train: pd.Series
    ) -> Optional[tuple]:
        """Encode an inner train/validation split of the training rows for tuning.

        Returns None when the training window is too small to split (fewer than
        20 rows, or a class missing from either side).
        """
        if len(X_train) < 20:
            return None
        positions = np.arange(len(X_train))
        stratify = (
            y_train.values
            if task == "classification" and y_train.value_counts().min() >= 2
            else None
        )
        try:
            tr, va = train_test_split(
                positions, test_size=0.2, random_state=self.random_seed, stratify=stratify
            )
        except ValueError:
            tr, va = train_test_split(positions, test_size=0.2, random_state=self.random_seed)
        y_tr, y_va = y_train.iloc[tr], y_train.iloc[va]
        if task == "classification" and (y_tr.nunique() < y_train.nunique() or y_va.nunique() < 2):
            return None
        enc = AutoEncoder()
        X_tr = enc.fit_transform(X_train.iloc[tr], y_tr)
        X_va = enc.transform(X_train.iloc[va])
        return X_tr, y_tr, X_va, y_va

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Features for prediction

        Returns:
            predictions: Model predictions (original class labels for classification)
        """
        X_encoded = self._encode(X)
        assert self.model is not None  # checked by _encode()
        predictions = self.model.predict(X_encoded)
        if self.task == "classification" and self.label_encoder is not None:
            predictions = self.label_encoder.inverse_transform(np.asarray(predictions).astype(int))
        return predictions

    def _encode(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        if self.preprocessor is None:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
        if self.time_column is not None and self.time_column in X.columns:
            X = X.drop(columns=[self.time_column])
        if self.entity_column is not None:
            X = X.drop(columns=[self.entity_column], errors="ignore")
        return self.preprocessor.transform(X)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predict class probabilities (classification only).

        Columns follow ``self.classes_``.
        """
        if self.task != "classification":
            raise ValueError("predict_proba only available for classification tasks")
        X_encoded = self._encode(X)
        assert self.model is not None  # checked by _encode()
        return self.model.predict_proba(X_encoded)

    def fit_temporal(
        self,
        data: pd.DataFrame,
        timestamp_col: str,
        target_col: str,
        horizon: int = 7,
        frequency: str = "D",
        exog_cols: Optional[List[str]] = None,
        use_walk_forward: bool = True,
        initial_train_size: Optional[int] = None,
        **temporal_kwargs: Any,
    ) -> "AutoXGBTrainer":
        """
        Fit a temporal forecasting model (Stage 5).

        This method uses the TemporalForecaster from Stage 5 to automatically
        generate temporal features and train a forecasting model.

        Args:
            data: DataFrame with time-series data
            timestamp_col: Name of timestamp column
            target_col: Name of target column
            horizon: Forecast horizon (number of steps ahead)
            frequency: Data frequency ('D'=daily, 'H'=hourly, 'W'=weekly, 'M'=monthly)
            exog_cols: List of exogenous variable columns
            use_walk_forward: Whether to use walk-forward validation
            initial_train_size: Initial training size for walk-forward validation
            **temporal_kwargs: Additional parameters for TemporalForecaster

        Returns:
            self: Fitted trainer instance

        Example:
            >>> trainer = AutoXGBTrainer(task='forecasting')
            >>> trainer.fit_temporal(
            ...     data=sales_data,
            ...     timestamp_col='date',
            ...     target_col='sales',
            ...     horizon=30,
            ...     frequency='D'
            ... )
            >>> forecast = trainer.predict_temporal(steps=30)
        """
        if not TEMPORAL_AVAILABLE:
            raise ImportError(
                "Temporal forecasting components not available. "
                "Please ensure autoxgb.temporal module is installed."
            )

        self.task = "forecasting"
        self.is_temporal = True
        self.time_column = timestamp_col

        # Initialize temporal forecaster
        self.temporal_forecaster = TemporalForecaster(
            horizon=horizon,
            frequency=frequency,
            use_exog=(exog_cols is not None and len(exog_cols) > 0),
            n_estimators=self.kwargs.get("n_estimators", 100),
            **temporal_kwargs,
        )

        # Fit the forecaster
        self.temporal_forecaster.fit(
            data=data,
            timestamp_col=timestamp_col,
            target_col=target_col,
            exog_cols=exog_cols,
        )

        # Walk-forward validation: refit a fresh forecaster on each fold's
        # training rows only, forecast the fold's test window, and score it.
        # No fold ever trains on rows after its test window starts.
        self.walk_forward_results = None
        self.training_metrics = {}
        if use_walk_forward:
            if initial_train_size is None:
                # Default to 70% of data for initial training
                initial_train_size = int(len(data) * 0.7)

            # Score the most recent regime with the most training history.
            # Align capped folds to the final row without changing their spacing.
            step_size = max(1, horizon // 3)
            remaining = len(data) - initial_train_size - horizon
            if remaining >= self.n_splits * step_size:
                initial_train_size += remaining % step_size

            validator = WalkForwardValidator(
                initial_train_size=initial_train_size,
                horizon=horizon,
                step_size=step_size,
                max_folds=self.n_splits,
                keep="last",
            )
            self.validator = validator

            ordered = data.sort_values(timestamp_col).reset_index(drop=True)
            period = 1
            features = getattr(self.temporal_forecaster, "temporal_features", None)
            if features is not None and getattr(features, "detected_period_", None):
                period = int(features.detected_period_)

            metrics_calculator = TemporalMetrics()
            fold_metrics = []
            for fold_idx, (train_idx, test_idx) in enumerate(validator.split(ordered)):
                fold_forecaster = TemporalForecaster(
                    horizon=horizon,
                    frequency=frequency,
                    use_exog=(exog_cols is not None and len(exog_cols) > 0),
                    n_estimators=self.kwargs.get("n_estimators", 100),
                    **temporal_kwargs,
                )
                train_rows = ordered.iloc[train_idx]
                test_rows = ordered.iloc[test_idx]
                fold_forecaster.fit(
                    data=train_rows,
                    timestamp_col=timestamp_col,
                    target_col=target_col,
                    exog_cols=exog_cols,
                )
                y_pred = fold_forecaster.predict(
                    steps=len(test_idx),
                    exog_future=test_rows[exog_cols] if exog_cols else None,
                )
                y_train = train_rows[target_col]
                # A fold shorter than one season cannot scale MASE by that
                # season, so fall back to the one-step naive forecast.
                fold_period = period if len(y_train) > period else 1
                scores = metrics_calculator.calculate_all(
                    y_true=test_rows[target_col].to_numpy(dtype=float),
                    y_pred=np.asarray(y_pred, dtype=float),
                    y_train=y_train.to_numpy(dtype=float),
                    seasonal_period=fold_period,
                )
                fold_metrics.append(
                    {
                        "fold": fold_idx,
                        "train_start": int(train_idx[0]),
                        "train_end": int(train_idx[-1]),
                        "test_start": int(test_idx[0]),
                        "test_end": int(test_idx[-1]),
                        "train_rows": len(train_idx),
                        "test_rows": len(test_idx),
                        **{
                            k: float(scores[k])
                            for k in ("mae", "rmse", "smape", "mase")
                            if k in scores
                        },
                    }
                )

            if fold_metrics:
                metric_keys = ["mae", "rmse", "smape", "mase"]
                df_m = pd.DataFrame(fold_metrics)[metric_keys]
                self.walk_forward_results = {
                    "n_splits": len(fold_metrics),
                    "folds": fold_metrics,
                    "mean": {k: float(v) for k, v in df_m.mean().items()},
                    "std": {k: float(v) for k, v in df_m.std(ddof=0).items()},
                }
                self.training_metrics = dict(self.walk_forward_results["mean"])

        dates = data[timestamp_col]
        self.manifest = training_manifest(
            data[[timestamp_col, *(exog_cols or []), target_col]],
            temporal_kwargs.get("random_state", temporal_kwargs.get("seed")),
            [_fmt_time(dates.min()), _fmt_time(dates.max())],
        )
        return self

    def predict_temporal(
        self,
        steps: int,
        last_data: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
        return_intervals: bool = False,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """
        Generate multi-step temporal forecast.

        Args:
            steps: Number of steps to forecast
            last_data: Recent data for generating lags (uses training data if None)
            exog_future: Future values of exogenous variables
            return_intervals: Whether to return prediction intervals

        Returns:
            Forecasts (if return_intervals=False) or dict with predictions and intervals

        Example:
            >>> forecast = trainer.predict_temporal(steps=30, return_intervals=True)
            >>> print(forecast['point_forecast'])
            >>> print(forecast['lower_bound'])
            >>> print(forecast['upper_bound'])
        """
        if self.temporal_forecaster is None:
            raise ValueError("Temporal forecaster not fitted. Call fit_temporal() first.")

        return self.temporal_forecaster.predict(
            steps=steps,
            last_data=last_data,
            exog_future=exog_future,
            return_intervals=return_intervals,
        )

    def save(self, path: Union[str, Path]) -> None:
        """
        Save the trained model and preprocessor.

        Args:
            path: Path to save the model
        """
        if self.model is None and self.temporal_forecaster is None:
            raise ValueError("No model to save. Call fit() or fit_temporal() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save everything as a pickle
        save_dict = {
            "model": self.model,
            "preprocessor": self.preprocessor,
            "task": self.task,
            "feature_names": self.feature_names,
            "best_params": self.best_params,
            "training_metrics": self.training_metrics,
            "manifest": self.manifest,
            "n_trials": self.n_trials,
            "time_column": self.time_column,
            "random_seed": self.random_seed,
            "temporal_forecaster": self.temporal_forecaster,
            "is_temporal": self.is_temporal,
            "label_encoder": self.label_encoder,
            "classes_": self.classes_,
            "n_splits": self.n_splits,
            "gap": self.gap,
            "split_by": self.split_by,
            "entity_column": self.entity_column,
            "cv": self.cv,
            "label_horizon": self.label_horizon,
            "embargo": self.embargo,
            "pruning": self.pruning,
            "n_jobs": self.n_jobs,
            "device": self.device,
            "optuna_jobs": self.optuna_jobs,
            "early_stopping_rounds": self.early_stopping_rounds,
            "metric": self.metric,
            "optimisation_metric": self.optimisation_metric,
            "walk_forward_results": self.walk_forward_results,
            "validation_info": self.validation_info,
        }

        write_model(path, pickle.dumps(save_dict))

    @classmethod
    def load(cls, path: Union[str, Path], *, verify: bool = True) -> "AutoXGBTrainer":
        """
        Load a trained model.

        Args:
            path: Path to the saved model from a trusted source.
            verify: Require a signature when a signing key is configured. Set to
                False only for trusted unsigned legacy files. Mismatches always fail.

        Returns:
            trainer: Loaded trainer instance
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        # Deserialise the same bytes we checked, without reopening the file.
        save_dict = pickle.load(BytesIO(read_model(path, verify=verify)))

        # Create new instance
        trainer = cls(
            task=save_dict["task"],
            n_trials=save_dict.get("n_trials", 100),
            time_column=save_dict.get("time_column"),
            entity_column=save_dict.get("entity_column"),
            cv=save_dict.get("cv", "walk_forward"),
            label_horizon=save_dict.get("label_horizon", 0),
            embargo=save_dict.get("embargo", 0),
            pruning=save_dict.get("pruning", False),
            n_jobs=save_dict.get("n_jobs"),
            device=save_dict.get("device"),
            optuna_jobs=save_dict.get("optuna_jobs", 1),
            early_stopping_rounds=save_dict.get("early_stopping_rounds"),
            random_seed=save_dict.get("random_seed", 42),
        )

        # Restore state
        trainer.model = save_dict["model"]
        trainer.preprocessor = save_dict["preprocessor"]
        trainer.feature_names = save_dict.get("feature_names")
        trainer.best_params = save_dict.get("best_params")
        trainer.training_metrics = save_dict.get("training_metrics")
        trainer.manifest = save_dict.get("manifest")
        if trainer.manifest:
            warn_on_version_change(trainer.manifest)
        trainer.temporal_forecaster = save_dict.get("temporal_forecaster")
        trainer.is_temporal = save_dict.get("is_temporal", False)
        trainer.label_encoder = save_dict.get("label_encoder")
        trainer.classes_ = save_dict.get("classes_")
        trainer.n_splits = save_dict.get("n_splits", 5)
        trainer.gap = save_dict.get("gap", 0)
        trainer.split_by = save_dict.get("split_by", "row")
        trainer.metric = save_dict.get("metric")
        trainer.optimisation_metric = save_dict.get("optimisation_metric")
        trainer.walk_forward_results = save_dict.get("walk_forward_results")
        trainer.validation_info = save_dict.get("validation_info") or {}

        return trainer
