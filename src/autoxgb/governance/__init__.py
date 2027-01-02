"""Governed modelling: an experiment ledger, a sealed out-of-time holdout and leakage checks.

These are the building blocks for using autoxgb from an AI agent: every fit is
counted, leakage is reported as structured findings, and the out-of-time
holdout stays sealed until it is unsealed once. See ``docs/ai-native.md``.

The MCP server is in :mod:`autoxgb.governance.mcp` and is imported separately.
"""

from autoxgb.governance.errors import GovernanceError
from autoxgb.governance.experiment import (
    GovernedExperiment,
    experiment_for_model,
    experiment_for_model_hash,
    list_experiments,
)
from autoxgb.governance.holdout import (
    HoldoutAlreadyUnsealedError,
    HoldoutSealedError,
    OutOfTimeWindow,
    SealedHoldout,
)
from autoxgb.governance.leakage import (
    LeakageError,
    LeakageFinding,
    LeakageReport,
    check_leakage,
)
from autoxgb.governance.ledger import ExperimentLedger, data_fingerprint

__all__ = [
    "ExperimentLedger",
    "GovernanceError",
    "GovernedExperiment",
    "HoldoutAlreadyUnsealedError",
    "HoldoutSealedError",
    "LeakageError",
    "LeakageFinding",
    "LeakageReport",
    "OutOfTimeWindow",
    "SealedHoldout",
    "check_leakage",
    "data_fingerprint",
    "experiment_for_model",
    "experiment_for_model_hash",
    "list_experiments",
]
