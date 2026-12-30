"""Pre-fit leakage checks that return structured findings.

The checks are heuristics on the data alone. They catch the blunt cases that are
common in credit and fraud data: a copy or near-copy of the label, a column
dated after the row's own timestamp, a row identifier, a row counter that tracks
time. They do not prove a dataset is clean. A feature computed with future
information before it reached autoxgb can look perfectly ordinary; see issue
#21 for the open research question.

Each finding has a stable ``code``, a ``severity`` (``error`` blocks a governed
fit, ``warning`` is recorded) and a ``suggested_action``.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from autoxgb.governance.errors import GovernanceError

Severity = Literal["error", "warning"]

LIMITATIONS = (
    "Heuristic checks on the data only. They catch label copies, strong single-column "
    "proxies, post-dated columns, identifiers and row counters. They cannot detect a "
    "feature that was computed with future information upstream."
)

CHECKS = (
    "target_copy",
    "target_proxy",
    "missingness_proxy",
    "future_dated_column",
    "time_proxy",
    "missing_time_column",
    "id_column",
    "outcome_name",
)
# Run only when the caller declares when columns become available.
AVAILABILITY_CHECKS = ("available_after_decision", "undeclared_availability")

_ISO_DURATION = re.compile(
    r"P(?=[0-9T])(?:[0-9]+Y)?(?:[0-9]+M)?(?:[0-9]+W)?(?:[0-9]+D)?"
    r"(?:T(?=[0-9])(?:[0-9]+H)?(?:[0-9]+M)?(?:[0-9]+S)?)?"
)

_ID_NAME = re.compile(
    r"(^|_)(id|uuid|guid|key|row|index|idx)$|^(id|uuid|guid)_|"
    r"(account|acct|customer|client|loan|card|application|app)_?(no|num|number|ref)$",
    re.IGNORECASE,
)
_DATE_NAME = re.compile(r"date|time|(^|_)(at|on|dt|ts)$|timestamp|day$|month$", re.IGNORECASE)
# Words that usually describe what happened after the decision being modelled.
_OUTCOME_WORDS = {
    "target",
    "label",
    "outcome",
    "chargeoff",
    "writeoff",
    "recovery",
    "recoveries",
    "collection",
    "collections",
    "settlement",
    "settled",
}


@dataclass(frozen=True)
class LeakageFinding:
    """One issue with one column."""

    code: str
    severity: Severity
    column: str
    message: str
    suggested_action: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LeakageReport:
    """All findings for one dataset, ordered errors first."""

    target: str
    time_column: str | None
    n_rows: int
    findings: list[LeakageFinding]
    checks_run: tuple[str, ...] = CHECKS

    @property
    def errors(self) -> list[LeakageFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[LeakageFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def ok(self) -> bool:
        """True when nothing would block a governed fit."""
        return not self.errors

    @property
    def columns_to_drop(self) -> list[str]:
        """Columns to remove for feature errors, not for an entity-disjointness violation."""
        return list(dict.fromkeys(f.column for f in self.errors if f.code != "entity_overlap"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target": self.target,
            "time_column": self.time_column,
            "n_rows": self.n_rows,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "columns_to_drop": self.columns_to_drop,
            "findings": [f.to_dict() for f in self.findings],
            "checks_run": list(self.checks_run),
            "limitations": LIMITATIONS,
        }

    def raise_for_errors(self) -> None:
        if not self.ok:
            raise LeakageError(self)


class LeakageError(GovernanceError):
    """Raised by a governed fit when a leakage check returns errors."""

    code = "LEAKAGE_DETECTED"

    def __init__(self, report: LeakageReport) -> None:
        cols = ", ".join(dict.fromkeys(f.column for f in report.errors))
        super().__init__(
            f"Leakage check found {len(report.errors)} blocking issue(s) in: {cols}",
            details=report.to_dict(),
            next_actions=(
                ["Use an entity-disjoint holdout in a new experiment"]
                if any(f.code == "entity_overlap" for f in report.errors)
                else [
                    f"Refit with drop_columns={report.columns_to_drop!r}",
                    "Or, if a finding is a false positive, refit with acknowledged={column: reason}",
                ]
            ),
        )
        self.report = report


def _parse_utc(series: pd.Series) -> pd.Series:
    """Preserve the inferred date order and retry only values that did not match."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        missed = parsed.isna() & series.notna()
        if missed.any():
            parsed.loc[missed] = pd.to_datetime(
                series[missed], format="mixed", errors="coerce", utc=True
            )
    return parsed


def _parse_dates(series: pd.Series) -> pd.Series | None:
    """Return UTC dates if most non-null values parse, else ``None``."""
    if pd.api.types.is_datetime64_any_dtype(series):
        if series.dt.tz is None:
            return series.dt.tz_localize("UTC")
        return series.dt.tz_convert("UTC")
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return None
    sample = series.dropna()
    if sample.empty:
        return None
    parsed = _parse_utc(series)
    if parsed.notna().sum() < 0.9 * len(sample):
        return None
    return parsed


def _is_binary(y: pd.Series) -> bool:
    return y.dropna().nunique() == 2


def _is_continuous(y: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(y) and y.dropna().nunique() > 20


def _single_column_auc(x: pd.Series, y: pd.Series) -> float | None:
    """Out-of-the-box AUC of one column for a binary target, folded to >= 0.5."""
    from sklearn.metrics import roc_auc_score

    keep = x.notna() & y.notna()
    if keep.sum() < 20:
        return None
    xs, ys = x[keep], y[keep]
    if pd.api.types.is_numeric_dtype(xs) and not pd.api.types.is_bool_dtype(xs):
        score = xs.astype(float)
    elif xs.nunique() <= 50:
        # Category means are in-sample, so only low-cardinality columns are scored.
        positive = ys == sorted(ys.unique())[-1]
        score = positive.groupby(xs).transform("mean").astype(float)
    else:
        return None
    labels = (ys == sorted(ys.unique())[-1]).astype(int)
    if labels.nunique() < 2 or score.nunique() < 2:
        return None
    auc = float(roc_auc_score(labels, score))
    return max(auc, 1.0 - auc)


def _token_list(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _tokens(name: str) -> set[str]:
    return set(_token_list(name))


def validate_availability(availability: dict[str, str]) -> None:
    """Raise unless ``availability`` maps column names to ISO 8601 durations."""
    if not isinstance(availability, dict):
        raise GovernanceError(
            "availability must map column names to ISO 8601 durations",
            code="INVALID_ARGUMENT",
        )
    for column, value in availability.items():
        if not (isinstance(value, str) and _ISO_DURATION.fullmatch(value)):
            raise GovernanceError(
                f"Availability of {column!r} must be an ISO 8601 duration such as 'P0D', "
                f"'P30D' or 'P1M', got {value!r}",
                code="INVALID_ARGUMENT",
                details={"column": str(column), "value": str(value)},
            )


def check_leakage(
    frame: pd.DataFrame,
    target: str,
    *,
    time_column: str | None = None,
    id_columns: list[str] | tuple[str, ...] = (),
    proxy_error: float = 0.98,
    proxy_warning: float = 0.90,
    availability: dict[str, str] | None = None,
) -> LeakageReport:
    """Check a dataset for common kinds of leakage before fitting.

    Args:
        frame: The rows you plan to fit on, including the target.
        target: The label column.
        time_column: The row's as-of time. Date comparisons assume naive timestamps
            in both the time column and feature columns are in UTC. A numeric
            (non-boolean) time column is kept as-is: it is not parsed as epoch
            timestamps and feature dates are not compared against it as future-dated;
            the `time_proxy` check still uses its numeric values.
        id_columns: Columns you have already declared as identifiers (for example
            an entity column). They are skipped, not reported.
        proxy_error: Single-column AUC (binary target) or absolute Spearman
            correlation (continuous target) at or above which a column is an error.
        proxy_warning: The same measure at or above which a column is a warning.
        availability: How long after ``time_column`` each column's value is known, as
            ISO 8601 durations (``{"bureau_score": "P0D", "balance_eom": "P1M"}``).
            Any lag above zero is an error, because the value does not exist yet when a
            new row is scored; a feature without an entry is a warning. ``None`` skips
            both checks.

    Returns:
        A :class:`LeakageReport`. Nothing is raised for findings; call
        ``raise_for_errors()`` to turn errors into a :class:`LeakageError`.
    """
    if target not in frame.columns:
        raise GovernanceError(
            f"Target column {target!r} not found",
            code="COLUMN_NOT_FOUND",
            details={"column": target, "columns": [str(c) for c in frame.columns]},
        )
    if time_column is not None and time_column not in frame.columns:
        raise GovernanceError(
            f"Time column {time_column!r} not found",
            code="COLUMN_NOT_FOUND",
            details={"column": time_column},
        )
    if isinstance(id_columns, str):
        raise GovernanceError(
            f"id_columns must be a sequence of column names, not a string; "
            f"pass [{id_columns!r}] instead",
            code="INVALID_ARGUMENT",
            details={"id_columns": id_columns},
        )
    if not (0 < proxy_warning <= proxy_error <= 1):
        raise GovernanceError(
            f"proxy thresholds must satisfy 0 < proxy_warning <= proxy_error <= 1 "
            f"(got proxy_warning={proxy_warning}, proxy_error={proxy_error})",
            code="INVALID_ARGUMENT",
            details={"proxy_warning": proxy_warning, "proxy_error": proxy_error},
        )

    if availability is not None:
        if time_column is None:
            raise GovernanceError(
                "availability needs a time_column to measure from", code="TIME_COLUMN_REQUIRED"
            )
        validate_availability(availability)

    y = frame[target]
    n = len(frame)
    skip = {target, time_column, *id_columns}
    features = [c for c in frame.columns if c not in skip]
    findings: list[LeakageFinding] = []

    def add(code: str, severity: Severity, column: Any, message: str, action: str, **ev: Any):
        findings.append(LeakageFinding(code, severity, str(column), message, action, ev))

    raw_time = frame[time_column] if time_column is not None else None
    numeric_time = (
        raw_time is not None
        and pd.api.types.is_numeric_dtype(raw_time)
        and not pd.api.types.is_bool_dtype(raw_time)
    )
    times = None if raw_time is None or numeric_time else _parse_utc(raw_time)

    target_tokens = _tokens(str(target))
    for col in features:
        x = frame[col]
        name = str(col)

        # --- declared availability
        if availability is not None:
            if col not in availability:
                add(
                    "undeclared_availability",
                    "warning",
                    col,
                    f"No availability was declared for {name!r}",
                    f"Declare how long after {time_column!r} its value is known",
                )
            elif re.search("[1-9]", availability[col]):
                add(
                    "available_after_decision",
                    "error",
                    col,
                    f"{name!r} is only known {availability[col]} after {time_column!r}",
                    "Drop the column; its value does not exist yet when a new row is scored",
                    availability=availability[col],
                )

        # --- copies and proxies of the target
        both = x.notna() & y.notna()
        if both.sum() and (x[both].astype(str) == y[both].astype(str)).all():
            add(
                "target_copy",
                "error",
                col,
                f"{name!r} equals the target on every row where both are present",
                "Drop the column",
                rows_compared=int(both.sum()),
            )
            continue
        if not pd.api.types.is_float_dtype(x) and 1 < x.nunique() <= n / 5 and both.sum():
            purity = y[both].groupby(x[both]).nunique()
            if (purity == 1).all() and y[both].nunique() > 1:
                add(
                    "target_copy",
                    "error",
                    col,
                    f"Each value of {name!r} maps to exactly one target value",
                    "Drop the column, or explain why it is known before the outcome",
                    distinct_values=int(x.nunique()),
                )
                continue

        strength: float | None = None
        measure = ""
        if _is_binary(y):
            strength, measure = _single_column_auc(x, y), "single_column_auc"
        elif _is_continuous(y) and pd.api.types.is_numeric_dtype(x):
            keep = both
            if keep.sum() >= 20 and x[keep].nunique() > 1:
                rho = x[keep].astype(float).corr(y[keep].astype(float), method="spearman")
                strength, measure = (None if np.isnan(rho) else abs(float(rho))), "abs_spearman"
        if strength is not None and strength >= proxy_warning:
            severity: Severity = "error" if strength >= proxy_error else "warning"
            wording = (
                "separates the target almost perfectly"
                if severity == "error"
                else "strongly separates the target"
            )
            add(
                "target_proxy",
                severity,
                col,
                f"{name!r} alone {wording} ({measure} = {strength:.3f})",
                "Check when this value becomes known; drop it if that is after the outcome",
                measure=measure,
                value=round(strength, 4),
                threshold=proxy_error if severity == "error" else proxy_warning,
            )

        if _is_binary(y) and x.isna().any():
            miss_auc = _single_column_auc(x.isna(), y)
            if miss_auc is not None and miss_auc >= proxy_warning:
                miss_severity: Severity = "error" if miss_auc >= proxy_error else "warning"
                miss_wording = (
                    "separates the target almost perfectly"
                    if miss_severity == "error"
                    else "strongly separates the target"
                )
                add(
                    "missingness_proxy",
                    miss_severity,
                    col,
                    f"{name!r} missingness alone {miss_wording} "
                    f"(single_column_auc = {miss_auc:.3f})",
                    "Check whether missingness depends on the outcome; drop the column if "
                    "it is only populated after the event",
                    measure="single_column_auc",
                    value=round(miss_auc, 4),
                    threshold=proxy_error if miss_severity == "error" else proxy_warning,
                    missing_rate=round(float(x.isna().mean()), 4),
                )

        # --- time
        dates = _parse_dates(x) if _DATE_NAME.search(name) or is_dt(x) else None
        if times is not None and dates is not None:
            known = dates.notna() & times.notna()
            if known.sum():
                later = float((dates[known] > times[known]).mean())
                if later >= 0.01:
                    add(
                        "future_dated_column",
                        "error",
                        col,
                        f"{name!r} is later than {time_column!r} on {later:.1%} of rows",
                        "Drop the column; a date after the as-of time is not known at "
                        "decision time",
                        share_after_time_column=round(later, 4),
                    )
        elif time_column is None and dates is not None:
            add(
                "missing_time_column",
                "warning",
                col,
                f"{name!r} looks like a date but no time_column was given; validation "
                "will use a random split",
                f"Pass time_column={name!r} if rows are time-ordered",
            )
        time_values = raw_time if numeric_time else times
        if (
            time_values is not None
            and dates is None
            and pd.api.types.is_numeric_dtype(x)
            and not pd.api.types.is_bool_dtype(x)
            and x.nunique() > 20
        ):
            keep = x.notna() & time_values.notna()
            if keep.sum() >= 20:
                if pd.api.types.is_datetime64_any_dtype(time_values):
                    time_numeric = (
                        pd.Series(time_values[keep].astype("int64"), index=x[keep].index)
                        .astype(float)
                    )
                else:
                    time_numeric = pd.Series(time_values[keep], index=x[keep].index).astype(float)
                rho = x[keep].astype(float).corr(time_numeric, method="spearman")
                if not np.isnan(rho) and abs(rho) >= 0.99:
                    add(
                        "time_proxy",
                        "warning",
                        col,
                        f"{name!r} moves with {time_column!r} (|Spearman| = {abs(rho):.3f}); "
                        "it may be a row counter or cumulative total",
                        "Drop it unless the trend is meaningful; tree models cannot "
                        "extrapolate it past the training window",
                        abs_spearman=round(abs(float(rho)), 4),
                    )

        # --- identifiers
        nunique = x.nunique()
        unique_ratio = nunique / max(1, int(x.notna().sum()))
        integer_like = pd.api.types.is_integer_dtype(x)
        text_like = pd.api.types.is_object_dtype(x) or pd.api.types.is_string_dtype(x)
        if n >= 20 and dates is None:
            if _ID_NAME.search(name) and unique_ratio >= 0.5 and not pd.api.types.is_float_dtype(x):
                add(
                    "id_column",
                    "error",
                    col,
                    f"{name!r} looks like an identifier ({unique_ratio:.0%} distinct)",
                    "Drop it, or declare it as the entity column",
                    unique_ratio=round(unique_ratio, 4),
                )
            elif text_like and unique_ratio >= 0.98:
                add(
                    "id_column",
                    "error",
                    col,
                    f"{name!r} is text with a distinct value on almost every row",
                    "Drop it, or declare it as the entity column",
                    unique_ratio=round(unique_ratio, 4),
                )
            elif integer_like and unique_ratio >= 0.98 and x.dropna().is_monotonic_increasing:
                add(
                    "id_column",
                    "warning",
                    col,
                    f"{name!r} is a distinct, increasing integer: probably a row number",
                    "Drop it unless it is a real quantity",
                    unique_ratio=round(unique_ratio, 4),
                )

        # --- names that describe outcomes
        ordered_tokens = _token_list(name)
        tokens = set(ordered_tokens)
        paired = {a + b for a, b in zip(ordered_tokens, ordered_tokens[1:], strict=False)}
        # The target's own name counts only when all of its words appear:
        # sharing one word (is_employed vs target is_default) is not a hit.
        target_hit = target_tokens if target_tokens and target_tokens <= tokens else set()
        hits = sorted(((tokens | paired) & _OUTCOME_WORDS) | target_hit)
        if hits:
            add(
                "outcome_name",
                "warning",
                col,
                f"The name {name!r} suggests information recorded after the outcome "
                f"({', '.join(hits)})",
                "Confirm the value is known at decision time",
                matched=hits,
            )

    findings.sort(key=lambda f: (f.severity != "error", f.column, f.code))
    return LeakageReport(
        target=str(target),
        time_column=time_column,
        n_rows=n,
        findings=findings,
        checks_run=CHECKS if availability is None else (*CHECKS, *AVAILABILITY_CHECKS),
    )


def is_dt(series: pd.Series) -> bool:
    return bool(pd.api.types.is_datetime64_any_dtype(series))
