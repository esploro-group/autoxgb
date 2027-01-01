"""Hyperparameter optimization using Optuna."""

import os
from typing import Any, Callable, Dict, Literal, Optional

import numpy as np
import optuna
from optuna.samplers import TPESampler

# Suppress Optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


class HyperparameterOptimizer:
    """
    Optuna-based hyperparameter optimization for XGBoost.

    Optimizes:
    - Tree parameters (max_depth, min_child_weight, etc.)
    - Learning parameters (learning_rate, subsample, etc.)
    - Regularization (lambda, alpha)
    """

    def __init__(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = None,
        n_jobs: int = 1,
        random_seed: int = 42,
        direction: Literal["minimize", "maximize"] = "maximize",
        show_progress_bar: Optional[bool] = None,
        pruner: Optional[optuna.pruners.BasePruner] = None,
    ) -> None:
        """
        Initialize the optimizer.

        Args:
            n_trials: Number of optimization trials
            timeout: Optional timeout in seconds
            n_jobs: Number of parallel jobs
            random_seed: Random seed for reproducibility
            direction: Optimization direction ('maximize' or 'minimize')
            pruner: Optional rule for stopping trials on intermediate scores

        Raises:
            ValueError: If n_trials is not a positive integer.
        """
        if (
            isinstance(n_trials, bool)
            or not isinstance(n_trials, (int, np.integer))
            or n_trials < 1
        ):
            raise ValueError("n_trials must be a positive integer")

        self.n_trials = n_trials
        self.timeout = timeout
        self.n_jobs = n_jobs
        self.random_seed = random_seed
        self.direction = direction
        self.pruner = pruner
        if show_progress_bar is None:
            show_progress_bar = os.environ.get("AUTOXGB_PROGRESS_BAR", "1") != "0"
        self.show_progress_bar = show_progress_bar

        self.study: Optional[optuna.Study] = None
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_value: Optional[float] = None

    def optimize(
        self,
        objective_fn: Callable[[optuna.Trial], float],
        study_name: Optional[str] = None,
        callbacks: Optional[list] = None,
    ) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.

        Args:
            objective_fn: Objective function that takes a trial and returns a score
            study_name: Optional name for the study

        Returns:
            best_params: Best hyperparameters found
        """
        # Create Optuna study
        # Optuna 5 turned on multivariate TPE and the constant liar by default.
        # Keep the independent TPE that autoxgb has always used so seeded
        # searches sample the same way they did under optuna 4.
        sampler = TPESampler(seed=self.random_seed, multivariate=False, constant_liar=False)
        self.study = optuna.create_study(
            study_name=study_name or "xgboost_optimization",
            direction=self.direction,
            sampler=sampler,
            pruner=self.pruner,
        )

        # Run optimization
        self.study.optimize(
            objective_fn,
            n_trials=self.n_trials,
            timeout=self.timeout,
            n_jobs=self.n_jobs,
            show_progress_bar=self.show_progress_bar,
            callbacks=callbacks or None,
        )

        # Extract best results
        self.best_params = self.study.best_params
        self.best_value = self.study.best_value

        return self.best_params

    def get_default_search_space(self, trial: optuna.Trial, task: str) -> Dict[str, Any]:
        """
        Define default XGBoost parameter search space.

        Args:
            trial: Optuna trial object
            task: Task type ('classification' or 'regression')

        Returns:
            params: Suggested parameters for this trial
        """
        params: Dict[str, Any] = {
            # Tree structure
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
            # Learning parameters
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            # Sampling
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.6, 1.0),
            # Regularization
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 1.0),
        }

        # Task-specific parameters
        if task == "classification":
            params["objective"] = "binary:logistic"
            params["eval_metric"] = "logloss"
        else:
            params["objective"] = "reg:squarederror"
            params["eval_metric"] = "rmse"

        # Fixed parameters
        params["random_state"] = self.random_seed
        params["verbosity"] = 0

        return params

    def plot_optimization_history(self, save_path: Optional[str] = None) -> None:
        """
        Plot optimization history.

        Args:
            save_path: Optional path to save the plot
        """
        if self.study is None:
            raise ValueError("No study found. Run optimize() first.")

        try:
            from optuna.visualization import (
                plot_optimization_history,
                plot_param_importances,
            )
            import plotly.graph_objects  # noqa: F401  (needed by optuna.visualization)

            # Create optimization history plot
            fig = plot_optimization_history(self.study)

            if save_path:
                fig.write_html(f"{save_path}_history.html")

            # Create parameter importance plot
            fig = plot_param_importances(self.study)

            if save_path:
                fig.write_html(f"{save_path}_importances.html")

        except ImportError:
            # Plotly not available, skip visualization
            pass
