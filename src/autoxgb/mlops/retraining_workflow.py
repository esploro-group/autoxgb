"""Automated retraining workflow for continuous operations.

This module provides automated model retraining workflows:
- Scheduled retraining triggers
- Drift-based retraining
- Performance-based retraining
- Training pipeline orchestration
"""

from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from autoxgb import AutoXGBTrainer
from autoxgb.mlops.drift_detector import DriftDetector
from autoxgb.mlops.performance_monitor import PerformanceMonitor


class RetrainingWorkflow:
    """Automated model retraining workflow.

    Orchestrates model retraining based on:
    - Schedule (time-based)
    - Drift detection
    - Performance degradation
    - Manual triggers

    Args:
        model_name: Name/identifier for the model
        retraining_strategy: Strategy for retraining ("drift", "performance", "schedule", "combined")
        drift_threshold: Drift score threshold to trigger retraining (default: 0.3)
        performance_threshold: Minimum relative degradation to trigger retraining (0.1 = 10%).
            A zero-baseline degradation or metric-computation error still triggers.
        schedule_days: Days between scheduled runs, a positive integer (default: 30)
        min_retraining_interval_hours: Minimum hours between runs, a non-negative
            integer (default: 24)

    Raises:
        ValueError: If the strategy is unknown, a threshold is negative or non-finite,
            or a scheduling interval is invalid.

    Example:
        >>> workflow = RetrainingWorkflow(
        ...     model_name="production_model",
        ...     retraining_strategy="combined"
        ... )
        >>> should_retrain, reason = workflow.should_retrain(
        ...     drift_detector=detector,
        ...     performance_monitor=monitor
        ... )
        >>> if should_retrain:
        ...     new_model = workflow.retrain(X_train, y_train)
    """

    def __init__(
        self,
        model_name: str,
        retraining_strategy: str = "combined",
        drift_threshold: float = 0.3,
        performance_threshold: float = 0.1,
        schedule_days: int = 30,
        min_retraining_interval_hours: int = 24,
    ):
        strategies = ("drift", "performance", "schedule", "combined")
        if not isinstance(retraining_strategy, str) or retraining_strategy not in strategies:
            raise ValueError(f"retraining_strategy must be one of {', '.join(strategies)}")

        for name, threshold in (
            ("drift_threshold", drift_threshold),
            ("performance_threshold", performance_threshold),
        ):
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float, np.integer, np.floating))
                or not 0 <= threshold < np.inf
            ):
                raise ValueError(f"{name} must be a finite, non-negative number")

        for name, interval, minimum in (
            ("schedule_days", schedule_days, 1),
            ("min_retraining_interval_hours", min_retraining_interval_hours, 0),
        ):
            if (
                isinstance(interval, bool)
                or not isinstance(interval, (int, np.integer))
                or interval < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")

        self.model_name = model_name
        self.retraining_strategy = retraining_strategy
        self.drift_threshold = drift_threshold
        self.performance_threshold = performance_threshold
        self.schedule_days = schedule_days
        self.min_retraining_interval_hours = min_retraining_interval_hours

        self.retraining_history: List[Dict[str, Any]] = []
        self.last_retraining_time: Optional[datetime] = None

    def _now(self) -> datetime:
        last = self.last_retraining_time
        return datetime.now(tz=last.tzinfo if last is not None else None)

    def _validate_time(self, current_time: datetime) -> None:
        last = self.last_retraining_time
        if last is None:
            return
        if (current_time.utcoffset() is None) != (last.utcoffset() is None):
            raise ValueError(
                "current_time and the last retraining time must both be naive or aware"
            )
        if current_time < last:
            raise ValueError(f"current_time ({current_time}) precedes the last retraining ({last})")

    def should_retrain(
        self,
        drift_detector: Optional[DriftDetector] = None,
        performance_monitor: Optional[PerformanceMonitor] = None,
        current_time: Optional[datetime] = None,
    ) -> tuple[bool, str]:
        """Determine if model should be retrained.

        Args:
            drift_detector: DriftDetector instance with monitoring data
            performance_monitor: PerformanceMonitor instance with performance data
            current_time: Current timestamp (defaults to now)

        Returns:
            Tuple of (should_retrain: bool, reason: str)
        """
        if current_time is None:
            current_time = self._now()
        self._validate_time(current_time)

        # Check minimum interval
        if self.last_retraining_time is not None:
            hours_since_last = (current_time - self.last_retraining_time).total_seconds() / 3600
            if hours_since_last < self.min_retraining_interval_hours:
                return (
                    False,
                    f"Too soon since last retraining ({hours_since_last:.1f}h < {self.min_retraining_interval_hours}h)",
                )

        reasons = []

        # Check drift-based trigger
        if self.retraining_strategy in ["drift", "combined"]:
            if drift_detector and drift_detector.drift_history:
                latest_drift = drift_detector.drift_history[-1]
                if latest_drift["drift_score"] > self.drift_threshold:
                    reasons.append(f"Drift detected (score: {latest_drift['drift_score']:.2%})")

        # Check performance-based trigger
        if self.retraining_strategy in ["performance", "combined"]:
            if performance_monitor and performance_monitor.is_degraded():
                alerts = performance_monitor.performance_history[-1].get("degraded_metrics", [])
                changes = [
                    abs(alert["change_pct"])
                    for alert in alerts
                    if alert.get("change_pct") is not None
                ]
                if any(change > self.performance_threshold * 100 for change in changes):
                    avg_change = sum(changes) / len(changes)
                    reasons.append(f"Performance degradation detected (avg: {avg_change:.2f}%)")
                elif any(
                    alert.get("baseline") == 0 and alert.get("change_pct") is None
                    for alert in alerts
                ):
                    reasons.append("Performance degradation detected (change_pct: zero baseline)")

                for alert in alerts:
                    if alert["metric"] == "error":
                        reasons.append(
                            f"Performance metrics could not be computed: {alert['message']}"
                        )

        # Check schedule-based trigger
        if self.retraining_strategy in ["schedule", "combined"]:
            if self.last_retraining_time is None:
                reasons.append("Initial training required")
            else:
                days_since_last = (current_time - self.last_retraining_time).days
                if days_since_last >= self.schedule_days:
                    reasons.append(f"Scheduled retraining (last: {days_since_last} days ago)")

        if reasons:
            return True, "; ".join(reasons)
        else:
            return False, "No retraining triggers met"

    def retrain(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        task: str = "auto",
        n_trials: int = 50,
        test_size: float = 0.2,
        random_seed: int = 42,
        callback: Optional[Callable] = None,
        current_time: Optional[datetime] = None,
    ) -> AutoXGBTrainer:
        """Execute model retraining.

        Args:
            X_train: Training features
            y_train: Training target
            task: Task type ("auto", "classification", "regression")
            n_trials: Number of Optuna trials
            test_size: Validation set size
            random_seed: Random seed for reproducibility
            callback: Optional callback function called after training
            current_time: Timestamp recorded for this run, for replays
                (defaults to now)

        Returns:
            Trained AutoXGBTrainer instance
        """
        self._validate_time(current_time if current_time is not None else self._now())
        start_time = perf_counter()

        # Train new model
        trainer = AutoXGBTrainer(
            task=task,
            n_trials=n_trials,
            random_seed=random_seed,
        )

        trainer.fit(X_train, y_train, test_size=test_size)

        training_duration = perf_counter() - start_time
        record_time = current_time if current_time is not None else self._now()

        # Record retraining
        record = {
            "timestamp": record_time,
            "training_duration": training_duration,
            "n_samples": len(X_train),
            "n_features": len(X_train.columns),
            "task_type": trainer.task,
            "n_trials": n_trials,
            "metrics": trainer.training_metrics,
            "best_params": trainer.best_params,
        }

        self.retraining_history.append(record)
        self.last_retraining_time = record_time

        # Call callback if provided
        if callback:
            callback(trainer, record)

        return trainer

    def get_retraining_summary(self) -> pd.DataFrame:
        """Get summary of retraining history.

        Returns:
            DataFrame with retraining history
        """
        if not self.retraining_history:
            return pd.DataFrame()

        summary_data = []
        for record in self.retraining_history:
            row = {
                "timestamp": record["timestamp"],
                "training_duration": record["training_duration"],
                "n_samples": record["n_samples"],
                "n_features": record["n_features"],
                "task_type": record["task_type"],
                "n_trials": record["n_trials"],
            }
            # Add metrics
            if record.get("metrics"):
                for metric, value in record["metrics"].items():
                    row[f"metric_{metric}"] = value

            summary_data.append(row)

        return pd.DataFrame(summary_data)

    def generate_report(self) -> str:
        """Generate retraining workflow report.

        Returns:
            Formatted report text
        """
        sections = []

        sections.append("# Retraining Workflow Report\n")

        # Configuration
        sections.append("## Configuration\n")
        sections.append(f"**Model Name:** {self.model_name}")
        sections.append(f"**Strategy:** {self.retraining_strategy}")
        sections.append(f"**Drift Threshold:** {self.drift_threshold:.2%}")
        sections.append(f"**Performance Threshold:** {self.performance_threshold:.2%}")
        sections.append(f"**Schedule:** Every {self.schedule_days} days")
        sections.append(f"**Min Interval:** {self.min_retraining_interval_hours} hours\n")

        # Status
        sections.append("## Status\n")
        sections.append(f"**Total Retraining Events:** {len(self.retraining_history)}")
        if self.last_retraining_time:
            sections.append(f"**Last Retraining:** {self.last_retraining_time}")
            hours_since = (self._now() - self.last_retraining_time).total_seconds() / 3600
            sections.append(f"**Time Since Last:** {hours_since:.1f} hours\n")
        else:
            sections.append("**Last Retraining:** Never\n")

        # Retraining history
        if self.retraining_history:
            sections.append("## Recent Retraining Events\n")
            for i, record in enumerate(self.retraining_history[-5:], 1):
                sections.append(f"### Event #{len(self.retraining_history) - 5 + i}\n")
                sections.append(f"**Timestamp:** {record['timestamp']}")
                sections.append(f"**Duration:** {record['training_duration']:.1f}s")
                sections.append(f"**Samples:** {record['n_samples']:,}")
                sections.append(f"**Features:** {record['n_features']}")
                sections.append(f"**Trials:** {record['n_trials']}\n")

                if record.get("metrics"):
                    sections.append("**Performance Metrics:**")
                    for metric, value in record["metrics"].items():
                        sections.append(f"- {metric}: {value:.4f}")
                    sections.append("")

        return "\n".join(sections)

    def save_report(self, output_path: Union[str, Path]) -> Path:
        """Save retraining workflow report to file.

        Args:
            output_path: Path to save report

        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = self.generate_report()
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

        return output_path
