"""Model explainability and interpretation modules."""

from autoxgb.explainability.reason_codes import (
    compute_reason_codes,
    fold_shap_values,
    load_reason_code_table,
)
from autoxgb.explainability.shap_analyzer import SHAPAnalyzer

__all__ = [
    "SHAPAnalyzer",
    "compute_reason_codes",
    "fold_shap_values",
    "load_reason_code_table",
]
