"""A sealed out-of-time holdout.

An out-of-time (OOT) window is declared before any model is fitted. Rows in the
window are kept away from training and tuning, and no metric is computed on
them until the holdout is unsealed. Unsealing happens once, names the model
being judged and a reason, and is written to the experiment ledger together
with that model's OOT metrics. Any later evaluation on the window is allowed but
recorded, and any fit after the unseal is flagged in the ledger, so a reader can
see that the holdout is no longer untouched.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from autoxgb.governance.errors import GovernanceError
from autoxgb.governance.ledger import ExperimentLedger, data_fingerprint


class HoldoutSealedError(GovernanceError):
    """Raised when something tries to evaluate on the holdout before it is unsealed."""

    code = "HOLDOUT_SEALED"


class HoldoutAlreadyUnsealedError(GovernanceError):
    """Raised on a second unseal: the holdout can be unsealed only once."""

    code = "HOLDOUT_ALREADY_UNSEALED"


def _parse_times(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(values, errors="coerce")


def _align_bound(
    bound: pd.Timestamp,
    times: pd.Series,
    *,
    name: str,
    value: str,
    time_column: str,
) -> pd.Timestamp:
    """Align a holdout boundary timestamp to the timezone of ``times``."""
    col_tz = times.dt.tz
    if col_tz is not None and bound.tz is None:
        return bound.tz_localize(col_tz)
    if col_tz is None and bound.tz is not None:
        raise GovernanceError(
            f"Holdout {name} {value!r} has a time zone, but column {time_column!r} does not",
            code="INVALID_HOLDOUT_WINDOW",
            details={"column": time_column, "boundary": name, "value": value},
            next_actions=[
                f"Provide a naive {name} without a time zone offset",
                f"Localize column {time_column!r} to a time zone",
            ],
        )
    return bound


@dataclass(frozen=True)
class OutOfTimeWindow:
    """Rows whose ``time_column`` is on or after ``start`` (and on or before ``end``).

    Rows before ``start`` are the development sample. Rows after ``end``, when
    ``end`` is given, belong to neither and are left out.

    When ``time_column`` is timezone-aware, a naive boundary (``start`` or
    ``end``) is localized to the column's timezone. Naive columns need naive
    boundaries; passing a timezone-aware boundary for a naive column raises
    :class:`GovernanceError` with code ``INVALID_HOLDOUT_WINDOW``.
    """

    time_column: str
    start: str
    end: str | None = None

    def __post_init__(self) -> None:
        start = self._parse_bound("start", self.start)
        if self.end is not None:
            end = self._parse_bound("end", self.end)
            if (start.tz is None) == (end.tz is None) and end < start:
                raise GovernanceError(
                    f"Holdout end {self.end!r} is before its start {self.start!r}",
                    code="INVALID_HOLDOUT_WINDOW",
                )

    @staticmethod
    def _parse_bound(name: str, value: str) -> pd.Timestamp:
        try:
            parsed = pd.Timestamp(value)
        except (ValueError, TypeError) as exc:
            raise GovernanceError(
                f"Holdout {name} {value!r} is not a valid date",
                code="INVALID_HOLDOUT_WINDOW",
            ) from exc
        if pd.isna(parsed):
            raise GovernanceError(
                f"Holdout {name} {value!r} is not a valid date",
                code="INVALID_HOLDOUT_WINDOW",
            )
        return parsed

    def times(self, frame: pd.DataFrame) -> pd.Series:
        if self.time_column not in frame.columns:
            raise GovernanceError(
                f"Time column {self.time_column!r} not found",
                code="COLUMN_NOT_FOUND",
                details={"column": self.time_column},
            )
        times = _parse_times(frame[self.time_column])
        bad = int(times.isna().sum())
        if bad:
            raise GovernanceError(
                f"{bad} rows have a missing or unparseable {self.time_column!r}; every row "
                "must be placed before or inside the out-of-time window",
                code="UNPARSEABLE_TIME",
                details={"column": self.time_column, "rows": bad},
                next_actions=["Clean or drop rows without a valid time before starting"],
            )
        return times

    def split(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return ``(development, holdout)``; neither contains the other's rows."""
        times = self.times(frame)
        start = _align_bound(
            pd.Timestamp(self.start),
            times,
            name="start",
            value=self.start,
            time_column=self.time_column,
        )
        before = times < start
        inside = ~before
        if self.end is not None:
            end = _align_bound(
                pd.Timestamp(self.end),
                times,
                name="end",
                value=self.end,
                time_column=self.time_column,
            )
            if end < start:
                raise GovernanceError(
                    f"Holdout end {self.end!r} is before its start {self.start!r}",
                    code="INVALID_HOLDOUT_WINDOW",
                )
            inside &= times <= end
        return frame.loc[before], frame.loc[inside]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SealedHoldout:
    """Guard around an :class:`OutOfTimeWindow`, with its state kept in the ledger.

    The state lives only in the ledger, so a new process (or a new MCP session)
    sees the same seal as the one that declared it.
    """

    def __init__(self, window: OutOfTimeWindow, ledger: ExperimentLedger) -> None:
        self.window = window
        self.ledger = ledger

    @property
    def unseal_entry(self) -> dict[str, Any] | None:
        found = self.ledger.entries("holdout_unsealed")
        return found[0] if found else None

    @property
    def is_sealed(self) -> bool:
        return self.unseal_entry is None

    def development(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The rows models may be fitted and tuned on."""
        return self.window.split(frame)[0]

    def guard(self) -> None:
        """Raise :class:`HoldoutSealedError` while the holdout is sealed."""
        if self.is_sealed:
            raise HoldoutSealedError(
                "The out-of-time holdout is sealed; it can only be evaluated by unsealing it "
                "once for a chosen model",
                details={"window": self.window.to_dict()},
                next_actions=[
                    "Compare candidates on development (walk-forward) metrics",
                    "Call unseal_holdout(model_id, reason) once for the final candidate",
                ],
            )

    def unseal(
        self,
        frame: pd.DataFrame,
        *,
        model_id: str,
        reason: str,
        evaluate: Callable[[pd.DataFrame], dict[str, Any]],
    ) -> dict[str, Any]:
        """Evaluate ``model_id`` on the holdout and record the single unseal.

        If ``evaluate`` raises, nothing is recorded and the holdout stays sealed.
        """
        if not reason or not reason.strip():
            raise GovernanceError(
                "Unsealing needs a reason, recorded in the ledger",
                code="REASON_REQUIRED",
                next_actions=["Say why this model is the final candidate"],
            )
        first = self.unseal_entry
        if first is not None:
            raise HoldoutAlreadyUnsealedError(
                f"The holdout was already unsealed for model {first.get('model_id')!r} "
                f"(ledger entry {first['seq']})",
                details={
                    "model_id": first.get("model_id"),
                    "seq": first["seq"],
                    "metrics": first.get("metrics"),
                },
                next_actions=[
                    "Use evaluate_holdout for a recorded post-unseal evaluation",
                    "Declare a new experiment with a later out-of-time window for a clean test",
                ],
            )
        holdout = self.window.split(frame)[1]
        metrics = evaluate(holdout)
        return self.ledger.append(
            "holdout_unsealed",
            model_id=model_id,
            reason=reason.strip(),
            window=self.window.to_dict(),
            holdout=data_fingerprint(holdout),
            metrics=metrics,
        )

    def evaluate(
        self,
        frame: pd.DataFrame,
        *,
        model_id: str,
        evaluate: Callable[[pd.DataFrame], dict[str, Any]],
    ) -> dict[str, Any]:
        """A recorded evaluation after the unseal. Raises while sealed."""
        self.guard()
        holdout = self.window.split(frame)[1]
        metrics = evaluate(holdout)
        return self.ledger.append(
            "holdout_evaluated",
            model_id=model_id,
            holdout_sha256=data_fingerprint(holdout)["sha256"],
            metrics=metrics,
        )
