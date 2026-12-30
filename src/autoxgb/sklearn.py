"""scikit-learn compatible estimators.

``AutoXGBClassifier`` and ``AutoXGBRegressor`` wrap :class:`AutoXGBTrainer`
so AutoXGBoost can be dropped into ``Pipeline``, ``cross_val_score``,
``GridSearchCV`` or anything else that speaks the estimator protocol.

Each ``fit`` runs the full AutoXGBoost loop (preprocessing + Optuna search),
so keep ``n_trials`` small when nesting inside another CV loop.

Example:
    >>> from sklearn.model_selection import TimeSeriesSplit, cross_val_score
    >>> from autoxgb.sklearn import AutoXGBClassifier
    >>> clf = AutoXGBClassifier(n_trials=10, metric="roc_auc")
    >>> cross_val_score(clf, X, y, cv=TimeSeriesSplit(5), scoring="roc_auc")
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from autoxgb.training.trainer import AutoXGBTrainer


class _AutoXGBBase(BaseEstimator):
    _task: str = "auto"

    def __init__(
        self,
        n_trials: int = 20,
        metric: str | None = None,
        time_column: str | None = None,
        n_splits: int = 5,
        gap: int | str = 0,
        test_size: float = 0.2,
        random_seed: int = 42,
        split_by: str = "row",
        entity_column: str | None = None,
        pruning: bool = False,
        n_jobs: int | None = None,
        device: str | None = None,
        optuna_jobs: int = 1,
        early_stopping_rounds: int | None = None,
        calibration: str | None = None,
        monotone_constraints: dict[str, int] | None = None,
        cv: str = "walk_forward",
        label_horizon: int = 0,
        embargo: int = 0,
    ) -> None:
        self.n_trials = n_trials
        self.pruning = pruning
        self.n_jobs = n_jobs
        self.device = device
        self.optuna_jobs = optuna_jobs
        self.early_stopping_rounds = early_stopping_rounds
        self.calibration = calibration
        self.monotone_constraints = monotone_constraints
        self.metric = metric
        self.time_column = time_column
        self.split_by = split_by
        self.cv = cv
        self.label_horizon = label_horizon
        self.embargo = embargo
        self.entity_column = entity_column
        self.n_splits = n_splits
        self.gap = gap
        self.test_size = test_size
        self.random_seed = random_seed

    def fit(self, X: Any, y: Any) -> _AutoXGBBase:
        X = _to_frame(X)
        self.trainer_ = AutoXGBTrainer(
            task=self._task,
            n_trials=self.n_trials,
            pruning=self.pruning,
            n_jobs=self.n_jobs,
            device=self.device,
            optuna_jobs=self.optuna_jobs,
            calibration=self.calibration,
            monotone_constraints=self.monotone_constraints,
            early_stopping_rounds=self.early_stopping_rounds,
            metric=self.metric,
            time_column=self.time_column,
            split_by=self.split_by,
            cv=self.cv,
            label_horizon=self.label_horizon,
            embargo=self.embargo,
            entity_column=self.entity_column,
            n_splits=self.n_splits,
            gap=self.gap,
            random_seed=self.random_seed,
        )
        self.trainer_.fit(X, np.asarray(y), test_size=self.test_size)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.best_params_ = self.trainer_.best_params
        self.validation_metrics_ = self.trainer_.training_metrics
        self.walk_forward_results_ = self.trainer_.walk_forward_results
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "trainer_")
        return np.asarray(self.trainer_.predict(_to_frame(X, self.feature_names_in_)))

    @property
    def booster_(self):
        """The fitted ``xgboost`` model (operates on preprocessed features)."""
        check_is_fitted(self, "trainer_")
        return self.trainer_.model


class AutoXGBClassifier(ClassifierMixin, _AutoXGBBase):
    """scikit-learn classifier backed by AutoXGBoost."""

    _task = "classification"

    def fit(self, X: Any, y: Any) -> AutoXGBClassifier:
        super().fit(X, y)
        self.classes_ = self.trainer_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "trainer_")
        return self.trainer_.predict_proba(_to_frame(X, self.feature_names_in_))


class AutoXGBRegressor(RegressorMixin, _AutoXGBBase):
    """scikit-learn regressor backed by AutoXGBoost."""

    _task = "regression"


def _to_frame(X: Any, columns: Any = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    X = np.asarray(X)
    if columns is None:
        columns = [f"feature_{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=list(columns))
