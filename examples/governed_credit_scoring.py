"""A governed synthetic credit-scoring experiment with a sealed OOT holdout.

This example deliberately includes a post-outcome ``chargeoff_amount`` field.
The governed API must refuse the first fit, then succeeds after that field is
removed. The out-of-time (OOT) holdout is declared before fitting and unsealed
exactly once, for the selected model.

Run from the repository root:

    OMP_NUM_THREADS=1 uv run python examples/governed_credit_scoring.py
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from autoxgb.governance import GovernedExperiment, LeakageError
from autoxgb.workspace import Workspace


def make_applications(n: int = 1_200, seed: int = 133) -> pd.DataFrame:
    """Generate reproducible, synthetic loan applications and one planted leak."""
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 730, n)), unit="D")
    income = rng.lognormal(10.8, 0.35, n)
    debt_to_income = np.clip(rng.normal(0.34, 0.12, n), 0.02, 0.95)
    utilisation = np.clip(rng.beta(2.2, 3.0, n), 0.01, 0.99)
    delinquencies = rng.poisson(0.35, n)
    inquiries = rng.poisson(1.0, n)
    employment = rng.choice(["employed", "self_employed", "unemployed"], n, p=[0.76, 0.16, 0.08])

    logit = (
        -2.5
        + 2.8 * (debt_to_income - 0.34)
        + 1.7 * (utilisation - 0.4)
        + 0.45 * np.minimum(delinquencies, 4)
        + 0.12 * np.minimum(inquiries, 5)
        - 0.45 * (np.log(income) - 10.8)
        + 0.7 * (employment == "unemployed")
    )
    default = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    chargeoff = np.where(default == 1, rng.uniform(500, 8_000, n), 0.0)

    return pd.DataFrame(
        {
            "application_date": dates.strftime("%Y-%m-%d"),
            "income": income.round(2),
            "debt_to_income_ratio": debt_to_income.round(3),
            "utilization_rate": utilisation.round(3),
            "delinquencies": delinquencies,
            "recent_inquiries": inquiries,
            "employment_status": employment,
            "default": default,
            # Deliberate post-outcome leakage: never available at application time.
            "chargeoff_amount": chargeoff.round(2),
        }
    )


def _format_metric(value: float | int | None) -> str:
    """Format a scalar metric for tabular terminal display without modifying it."""
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def _print_metrics_comparison(
    walk_forward: dict[str, object],
    dev_holdout: dict[str, object],
    oot_metrics: dict[str, object],
) -> None:
    """Print development metrics alongside the unsealed OOT metrics."""
    rows = oot_metrics.get("rows")
    if rows is not None:
        print(f"  OOT rows evaluated: {rows}")
    header = f"  {'metric':<18} {'walk_forward':>14} {'dev_holdout':>14} {'oot_unsealed':>14}"
    print(header)
    print(f"  {'-' * (len(header) - 2)}")
    for key in (
        "roc_auc",
        "brier_score",
        "log_loss",
        "accuracy",
        "gini_coefficient",
        "ks_statistic",
    ):
        wf_val = walk_forward.get(key)
        dev_val = dev_holdout.get(key)
        oot_val = oot_metrics.get(key)
        print(
            f"  {key:<18} "
            f"{_format_metric(wf_val if isinstance(wf_val, (int, float)) else None):>14} "
            f"{_format_metric(dev_val if isinstance(dev_val, (int, float)) else None):>14} "
            f"{_format_metric(oot_val if isinstance(oot_val, (int, float)) else None):>14}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-trials", type=int, default=2)
    parser.add_argument("--workdir", type=Path, default=None, help="default: a temp dir")
    args = parser.parse_args()

    if args.n_trials < 1 or args.n_trials > 3:
        parser.error("--n-trials must be between 1 and 3 for this quick example")

    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="autoxgb-governed-credit-"))
    workdir.mkdir(parents=True, exist_ok=True)
    csv_path = workdir / "applications.csv"
    make_applications().to_csv(csv_path, index=False)

    workspace = Workspace(root=workdir / "workspace")
    experiment = GovernedExperiment.start(
        csv_path,
        "default",
        time_column="application_date",
        holdout_start="2024-07-01",
        id_columns=[],
        name="Synthetic governed credit-scoring example",
        workspace=workspace,
    )

    declaration = experiment.report()
    holdout = declaration["holdout"]
    print("Declared out-of-time holdout (before fitting):")
    print(
        f"  {holdout['window']['time_column']} >= "
        f"{holdout['window']['start']} | rows={holdout['rows']} | state={holdout['state']}"
    )

    print("\nAttempting fit with the planted post-outcome field...")
    try:
        experiment.fit(
            n_trials=args.n_trials,
            n_splits=2,
            metric="log_loss",
        )
    except LeakageError as exc:
        refusal = exc.to_dict()
        print(f"  blocked: {refusal['error']['code']}")
        for finding in exc.report.errors:
            print(
                f"  finding: {finding.code} on {finding.column}; "
                f"action: {finding.suggested_action}"
            )
        drop_columns = exc.report.columns_to_drop
    else:
        raise RuntimeError("Expected the governed fit to block on chargeoff_amount")

    print(f"\nRefitting after dropping: {drop_columns}")
    fit = experiment.fit(
        n_trials=args.n_trials,
        drop_columns=drop_columns,
        n_splits=2,
        metric="log_loss",
    )
    model_id = fit["model_id"]
    dev_val = fit["metrics"].get("development_validation") or {}
    wf_mean = fit["metrics"].get("walk_forward_mean") or {}
    print(f"  model: {model_id}")
    print(
        "  development validation: "
        f"ROC AUC={_format_metric(dev_val.get('roc_auc'))}, "
        f"log_loss={_format_metric(dev_val.get('log_loss'))}, "
        f"brier_score={_format_metric(dev_val.get('brier_score'))}"
    )
    print(
        "  walk-forward mean:      "
        f"ROC AUC={_format_metric(wf_mean.get('roc_auc'))}, "
        f"log_loss={_format_metric(wf_mean.get('log_loss'))}"
    )

    # This is the only unseal call in the example. It is deliberately last
    # among experiment/evaluation operations; no later holdout evaluation occurs.
    print("\nUnsealing the declared holdout once for the selected model...")
    oot = experiment.unseal(
        model_id,
        reason=(
            "Selected after the governed development-only fit; "
            "no holdout metrics were viewed during selection."
        ),
    )
    print("\nDevelopment vs. OOT metrics:")
    _print_metrics_comparison(wf_mean, dev_val, oot["metrics"])

    card = experiment.model_card(
        model_id,
        intended_use=["Demonstrate a governed synthetic credit-risk modelling workflow."],
        limitations=[
            (
                "Synthetic data only; metrics are illustrative and not evidence of "
                "real-world performance."
            ),
            "Leakage checks are heuristics and cannot detect all upstream look-ahead features.",
            "This example is not credit-decision advice.",
        ],
    )
    governance = card["inventory"]["governance"]
    print("\nModel card Governance section:")
    print(f"  ledger_intact: {governance['ledger_intact']}")
    print(f"  fits_in_experiment: {governance['fits_in_experiment']}")
    print(f"  fit_attempts_in_experiment: {governance['fit_attempts_in_experiment']}")
    print(f"  dropped_columns: {governance['dropped_columns']}")
    print(f"  holdout: {governance['holdout']}")
    print(f"\nWorkspace: {workspace.root}")
    print(f"Model card: {card['path']}")


if __name__ == "__main__":
    main()
