"""Compare fold pruning on UCI credit default data, downloaded at runtime.

This is a timing benchmark. Each row represents a different customer without
an individual timestamp, so both modes use the same artificial order.
"""

import argparse
import platform
from time import perf_counter

import optuna
import pandas as pd
import xgboost

from autoxgb import AutoXGBTrainer
from autoxgb.datasets import fetch_credit_default


def run(data: pd.DataFrame, trials: int, seed: int, pruning: bool) -> None:
    trainer = AutoXGBTrainer(
        task="classification",
        time_column="order",
        n_splits=5,
        n_trials=trials,
        metric="roc_auc",
        random_seed=seed,
        pruning=pruning,
        n_jobs=1,
        device="cpu",
    )
    X, y = data.drop(columns="default"), data["default"]
    progress = []
    start = perf_counter()
    trainer.fit(X, y, test_size=0.2, progress_callback=progress.append)
    elapsed = perf_counter() - start
    print(
        f"trials={trials} pruning={pruning} "
        f"pruned={trainer.validation_summary().get('pruned_trials', 0)} "
        f"seconds={elapsed:.2f} best_cv_auc={progress[-1]['best_value']:.6f} "
        f"holdout_auc={trainer.training_metrics['roc_auc']:.6f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, nargs="+", default=[10])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = fetch_credit_default().sample(frac=1, random_state=args.seed).reset_index(drop=True)
    data["order"] = range(len(data))
    print(
        f"UCI credit default, shuffled timing benchmark, rows={len(data)} seed={args.seed} "
        f"folds=5 threads=1 cpu={platform.processor() or platform.machine()} "
        f"xgboost={xgboost.__version__} optuna={optuna.__version__}",
        flush=True,
    )
    for trials in args.n_trials:
        for pruning in (False, True):
            run(data, trials, args.seed, pruning)


if __name__ == "__main__":
    main()
