"""Research on forward returns in long symbol panels."""

import numpy as np
import pandas as pd

from autoxgb.templates.base import DomainTemplate

MARKET_TEMPLATE = "markets_return_direction"
RESEARCH_NOTICE = "Research template only. This model does not provide a trading signal."


def _periods(panel: pd.DataFrame) -> pd.Series:
    if not {"timestamp", "symbol"} <= set(panel):
        raise ValueError("Market data requires timestamp and symbol columns")
    times = panel["timestamp"]
    if not pd.api.types.is_numeric_dtype(times):
        times = pd.to_datetime(times, utc=True)
    if times.isna().any() or panel["symbol"].isna().any():
        raise ValueError("Missing timestamp or symbol in market panel")
    if pd.MultiIndex.from_arrays([times, panel["symbol"]]).has_duplicates:
        raise ValueError("Expected one row per timestamp and symbol")
    return times


def forward_returns(panel: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Return signed targets in input order. Missing future prices leave missing labels."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    times = _periods(panel)
    close = pd.to_numeric(panel["close"]).astype(float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("close prices must be finite and positive")
    # Offset on the shared calendar. A per-symbol shift could jump across missing
    # periods and extend a label beyond the purge window.
    periods, _ = pd.factorize(times, sort=True)
    prices = pd.Series(
        close.to_numpy(), index=pd.MultiIndex.from_arrays([periods, panel["symbol"]])
    )
    future = pd.MultiIndex.from_arrays([periods + horizon, panel["symbol"]])
    values = prices.reindex(future).to_numpy() / close.to_numpy() - 1
    return pd.Series(values, index=panel.index, name="forward_return")


class MarketReturnTemplate(DomainTemplate):
    def __init__(self):
        super().__init__(MARKET_TEMPLATE, "markets", "return_direction", RESEARCH_NOTICE)

    def _configure(self) -> None:
        self.required_features = ["timestamp", "symbol"]
        self.evaluation_metrics = ["hit_rate", "information_coefficient", "roc_auc", "rmse"]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        # Inference uses only the supplied point-in-time features.
        return data

    def prepare(self, data: pd.DataFrame, target: str, task: str) -> pd.DataFrame:
        """Keep the signed returns separate for ranking even in classification."""
        if task not in {"classification", "regression"}:
            raise ValueError("Market returns require classification or regression")
        if target in self.required_features:
            raise ValueError("Supply a separate signed forward-return target")
        data = data.copy()
        data["timestamp"] = _periods(data)
        data[target] = pd.to_numeric(data[target]).astype(float)
        if not np.isfinite(data[target]).all():
            raise ValueError("Forward returns must be finite")
        return data


def market_metrics(
    periods: np.ndarray, returns: np.ndarray, scores: np.ndarray, task: str
) -> dict[str, float]:
    """Average within-period Spearman correlations, weighting each valid period equally."""
    cutoff = 0.5 if task == "classification" else 0.0
    result = {"hit_rate": float(np.mean((scores > cutoff) == (returns > 0)))}
    frame = pd.DataFrame({"score": scores, "actual": returns}, index=periods)
    ranks = frame.groupby(level=0).rank()
    centered = ranks - ranks.groupby(level=0).transform("mean")
    cross = (centered.score * centered.actual).groupby(level=0).sum()
    squares = centered.pow(2).groupby(level=0).sum()
    scale = (squares.score * squares.actual).pow(0.5)
    ic = (cross / scale.where(scale > 0)).mean()
    if pd.notna(ic):
        result["information_coefficient"] = float(ic)
    return result
