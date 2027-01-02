"""Tests for the experiment ledger, the sealed holdout and the leakage checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autoxgb.governance import (
    ExperimentLedger,
    GovernanceError,
    GovernedExperiment,
    HoldoutAlreadyUnsealedError,
    HoldoutSealedError,
    LeakageError,
    OutOfTimeWindow,
    SealedHoldout,
    check_leakage,
    data_fingerprint,
    list_experiments,
)
from autoxgb.workspace import Workspace


def credit_frame(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """Synthetic credit applications with three planted leaks."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", periods=n, freq="D")
    util = rng.uniform(0, 1, n)
    late = rng.poisson(0.6, n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-2 + 3 * util + 0.8 * late)))).astype(int)
    return pd.DataFrame(
        {
            "application_date": dates.strftime("%Y-%m-%d"),
            "loan_id": [f"L{i:05d}" for i in range(n)],
            "utilization_rate": util.round(3),
            "income": rng.lognormal(10.5, 0.4, n).round(0),
            "late_payments": late,
            "region": rng.choice(["north", "south", "west"], n),
            "chargeoff_amount": y * rng.uniform(100, 1000, n),
            "closed_date": (dates + pd.to_timedelta(rng.integers(1, 90, n), unit="D")).strftime(
                "%Y-%m-%d"
            ),
            "default": y,
        }
    )


LEAKS = ["chargeoff_amount", "closed_date", "loan_id"]


# ----------------------------------------------------------------- ledger


def test_ledger_appends_counts_and_chains(tmp_path: Path):
    ledger = ExperimentLedger(tmp_path / "x" / "ledger.jsonl")
    first = ledger.append("fit", params={"n_trials": np.int64(3)}, value=np.float64(0.5))
    second = ledger.append("trial", value=float("nan"))
    assert (first["seq"], second["seq"]) == (1, 2)
    assert first["prev_sha256"] is None
    assert second["prev_sha256"] == first["entry_sha256"]
    assert second["value"] is None  # NaN is stored as null, so every line is strict JSON
    assert ledger.counts() == {"fit": 1, "trial": 1}
    assert [e["event"] for e in ledger.entries("trial")] == ["trial"]
    lines = (tmp_path / "x" / "ledger.jsonl").read_text().splitlines()
    assert [json.loads(line)["params"] for line in lines[:1]] == [{"n_trials": 3}]
    assert ledger.verify() == []


def test_ledger_verify_detects_edits_and_deletions(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(path)
    for i in range(3):
        ledger.append("fit", fit=i)
    lines = path.read_text().splitlines()

    edited = json.loads(lines[1])
    edited["fit"] = 99
    path.write_text("\n".join([lines[0], json.dumps(edited), lines[2]]) + "\n")
    assert any("entry 2" in p for p in ledger.verify())

    path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert ledger.verify()


def test_ledger_verify_reports_malformed_json_lines(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(path)
    ledger.append("fit", fit=0)
    ledger.append("fit", fit=1)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n")
        fh.write('{"format": 1, "seq": 3, "ev')

    problems = ledger.verify()
    assert problems == ["entry 3: line is not valid JSON"]
    with pytest.raises(ValueError) as err:
        ledger.entries()
    assert str(path) in str(err.value)
    assert "entry 3" in str(err.value)
    assert "not valid JSON" in str(err.value)


def test_ledger_entries_rejects_non_object_lines(tmp_path: Path):
    path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(path)
    ledger.append("fit", fit=0)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n[]\n")

    with pytest.raises(ValueError) as err:
        ledger.entries()
    assert str(path) in str(err.value)
    assert "entry 2" in str(err.value)
    assert "not a JSON object" in str(err.value)


def test_data_fingerprint_tracks_content_not_index():
    df = credit_frame(50)
    fp = data_fingerprint(df)
    assert fp["n_rows"] == 50 and fp["columns"][0] == "application_date"
    assert data_fingerprint(df.set_axis(range(100, 150)))["sha256"] == fp["sha256"]
    changed = df.copy()
    changed.loc[0, "income"] += 1
    assert data_fingerprint(changed)["sha256"] != fp["sha256"]


# ---------------------------------------------------------------- holdout


def test_window_splits_without_overlap():
    df = credit_frame(100)
    window = OutOfTimeWindow("application_date", "2019-03-01", "2019-03-31")
    dev, oot = window.split(df)
    assert pd.to_datetime(dev["application_date"]).max() < pd.Timestamp("2019-03-01")
    assert pd.to_datetime(oot["application_date"]).min() == pd.Timestamp("2019-03-01")
    assert pd.to_datetime(oot["application_date"]).max() == pd.Timestamp("2019-03-31")
    assert len(dev) == 59 and len(oot) == 31  # April rows belong to neither


def test_window_rejects_bad_input():
    with pytest.raises(GovernanceError) as err:
        OutOfTimeWindow("t", "2020-02-01", "2020-01-01")
    assert err.value.code == "INVALID_HOLDOUT_WINDOW"
    df = pd.DataFrame({"t": ["2020-01-01", "not a date"]})
    with pytest.raises(GovernanceError) as err:
        OutOfTimeWindow("t", "2020-01-01").split(df)
    assert err.value.code == "UNPARSEABLE_TIME"


def test_window_rejects_missing_or_unparseable_start_and_end():
    for start in ["", "nat", None, "soon"]:
        with pytest.raises(GovernanceError) as err:
            OutOfTimeWindow("t", start)
        assert err.value.code == "INVALID_HOLDOUT_WINDOW"
        assert "Holdout start" in err.value.message
    for end in ["", "nat", "soon"]:
        with pytest.raises(GovernanceError) as err:
            OutOfTimeWindow("t", "2020-01-01", end)
        assert err.value.code == "INVALID_HOLDOUT_WINDOW"
        assert "Holdout end" in err.value.message
    frame = pd.DataFrame({"t": ["2019-12-31", "2020-01-02"]})
    dev, hold = OutOfTimeWindow("t", "2020-01-01", None).split(frame)
    assert len(dev) == 1 and len(hold) == 1


@pytest.mark.parametrize(
    "dates, start, end, expected",
    [
        # Aware column (UTC) + naive start and end
        (
            pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"], utc=True),
            "2024-01-03",
            "2024-01-04",
            (2, 1),
        ),
        # Aware column (non-UTC) + naive start and end localized to column tz
        (
            pd.to_datetime(
                ["2024-01-01 00:00", "2024-01-01 08:00", "2024-01-01 10:00", "2024-01-01 12:00"]
            ).tz_localize("America/New_York"),
            "2024-01-01 10:00",
            "2024-01-01 11:00",
            (2, 1),
        ),
        # Aware column (UTC) + aware start, naive end
        (
            pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"], utc=True),
            "2024-01-03T00:00Z",
            "2024-01-04",
            (2, 1),
        ),
        # Aware column (non-UTC) + aware start, naive end that would appear earlier in UTC
        (
            pd.to_datetime(
                ["2024-01-01 18:00", "2024-01-01 19:00", "2024-01-01 20:30", "2024-01-01 22:00"]
            ).tz_localize("America/New_York"),
            "2024-01-01 20:00-05:00",  # 2024-01-02 01:00 UTC
            "2024-01-01 21:00",  # 2024-01-02 02:00 UTC in America/New_York
            (2, 1),
        ),
    ],
)
def test_window_split_aligns_timezone_mismatches(dates, start, end, expected):
    frame = pd.DataFrame({"t": dates, "y": [0, 1, 0, 1]})
    dev, hold = OutOfTimeWindow("t", start, end).split(frame)
    assert (len(dev), len(hold)) == expected


@pytest.mark.parametrize(
    "start, end",
    [
        # Naive column + aware start (UTC) and naive end
        ("2024-01-03T00:00Z", "2024-01-04"),
        # Naive column + aware start and end with offset
        ("2024-01-01 10:00+02:00", "2024-01-01 11:00+02:00"),
        # Naive column + naive start, aware end
        ("2024-01-03", "2024-01-04T00:00Z"),
    ],
)
def test_window_split_rejects_aware_boundary_for_naive_column(start, end):
    frame = pd.DataFrame(
        {
            "t": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"]),
            "y": [0, 1, 0, 1],
        }
    )
    with pytest.raises(GovernanceError) as err:
        OutOfTimeWindow("t", start, end).split(frame)
    assert err.value.code == "INVALID_HOLDOUT_WINDOW"
    assert "time zone" in err.value.message
    assert "naive" in " ".join(err.value.next_actions)


def test_window_split_rejects_end_before_start_after_alignment():
    frame = pd.DataFrame(
        {
            "t": pd.to_datetime(
                ["2024-01-01 18:00", "2024-01-01 19:00", "2024-01-01 20:30", "2024-01-01 22:00"]
            ).tz_localize("America/New_York"),
            "y": [0, 1, 0, 1],
        }
    )
    # 2024-01-01 22:00-05:00 is after 2024-01-01 21:00 in America/New_York,
    # even though 21:00 UTC would look earlier than 03:00 UTC on Jan 2.
    window = OutOfTimeWindow("t", "2024-01-01 22:00-05:00", "2024-01-01 21:00")
    with pytest.raises(GovernanceError) as err:
        window.split(frame)
    assert err.value.code == "INVALID_HOLDOUT_WINDOW"
    assert "is before its start" in err.value.message


def test_sealed_holdout_blocks_until_a_single_unseal(tmp_path: Path):
    df = credit_frame(100)
    ledger = ExperimentLedger(tmp_path / "ledger.jsonl")
    holdout = SealedHoldout(OutOfTimeWindow("application_date", "2019-03-01"), ledger)
    seen: list[int] = []

    def evaluate(rows: pd.DataFrame) -> dict:
        seen.append(len(rows))
        return {"rows": len(rows)}

    assert holdout.is_sealed
    with pytest.raises(HoldoutSealedError):
        holdout.evaluate(df, model_id="m1", evaluate=evaluate)
    assert seen == []  # nothing was computed on the sealed rows

    with pytest.raises(GovernanceError) as err:
        holdout.unseal(df, model_id="m1", reason="  ", evaluate=evaluate)
    assert err.value.code == "REASON_REQUIRED"

    def failing(rows: pd.DataFrame) -> dict:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        holdout.unseal(df, model_id="m1", reason="final", evaluate=failing)
    assert holdout.is_sealed  # a failed evaluation leaves the seal in place

    entry = holdout.unseal(df, model_id="m1", reason="best on walk-forward", evaluate=evaluate)
    assert entry["metrics"] == {"rows": 41} and not holdout.is_sealed

    with pytest.raises(HoldoutAlreadyUnsealedError) as again:
        holdout.unseal(df, model_id="m2", reason="try another", evaluate=evaluate)
    assert again.value.details["model_id"] == "m1"
    assert again.value.to_dict()["error"]["code"] == "HOLDOUT_ALREADY_UNSEALED"

    holdout.evaluate(df, model_id="m2", evaluate=evaluate)
    assert ledger.counts() == {"holdout_unsealed": 1, "holdout_evaluated": 1}
    # The seal state is read from the ledger, so a new guard sees it too.
    reopened = SealedHoldout(holdout.window, ExperimentLedger(ledger.path))
    assert not reopened.is_sealed


# ---------------------------------------------------------------- leakage


def test_check_leakage_finds_planted_leaks():
    report = check_leakage(credit_frame(), "default", time_column="application_date")
    by_column = {(f.column, f.code): f for f in report.findings}
    assert not report.ok
    assert report.columns_to_drop == ["chargeoff_amount", "closed_date", "loan_id"]
    assert by_column[("chargeoff_amount", "target_proxy")].severity == "error"
    assert by_column[("closed_date", "future_dated_column")].evidence == {
        "share_after_time_column": 1.0
    }
    assert by_column[("loan_id", "id_column")].severity == "error"
    assert by_column[("chargeoff_amount", "outcome_name")].severity == "warning"
    for clean in ("utilization_rate", "income", "late_payments", "region"):
        assert not [f for f in report.findings if f.column == clean], clean

    payload = report.to_dict()
    json.dumps(payload)  # an agent gets plain JSON
    assert payload["n_errors"] == 3 and payload["limitations"]
    with pytest.raises(LeakageError) as err:
        report.raise_for_errors()
    assert err.value.to_dict()["error"]["code"] == "LEAKAGE_DETECTED"


@pytest.mark.parametrize(
    "as_of, closed_dates",
    [
        ("2024-01-01 10:00+02:00", ["2024-01-01 08:00", "2024-01-01 09:00"]),
        ("2024-01-01 08:00", ["2024-01-01 10:00+02:00", "2024-01-01 11:00+02:00"]),
    ],
)
@pytest.mark.parametrize("as_strings", [False, True])
def test_check_leakage_compares_aware_and_naive_dates(as_of, closed_dates, as_strings):
    df = pd.DataFrame({"as_of": as_of, "closed_date": closed_dates, "y": [0, 1]})
    if not as_strings:
        df["as_of"] = pd.to_datetime(df["as_of"])
        df["closed_date"] = pd.to_datetime(df["closed_date"])

    report = check_leakage(df, "y", time_column="as_of")

    # The first date is the same instant as the as-of time. Only the second is later.
    by_column = {(f.column, f.code): f for f in report.errors}
    assert by_column[("closed_date", "future_dated_column")].evidence == {
        "share_after_time_column": 0.5
    }


@pytest.mark.parametrize(
    "as_of, closed_dates",
    [
        (["2024-01-01 08:00"] * 2, ["2024-01-01 08:00", "2024-01-01 11:00+02:00"]),
        (["2024-01-01 09:00+02:00", "2024-01-01 08:00"], ["2024-01-01 08:00"] * 2),
        # The first closing date establishes day-first order, so 01/02 is 1 February.
        (["2024-01-31 00:00", "2024-01-31 02:00+02:00"], ["31/01/2024", "01/02/2024"]),
    ],
)
def test_check_leakage_handles_mixed_timezone_strings(as_of, closed_dates):
    df = pd.DataFrame({"as_of": as_of, "closed_date": closed_dates, "y": [0, 1]})

    report = check_leakage(df, "y", time_column="as_of")

    by_column = {(f.column, f.code): f for f in report.errors}
    assert by_column[("closed_date", "future_dated_column")].evidence == {
        "share_after_time_column": 0.5
    }


def test_outcome_name_needs_all_of_the_targets_words():
    # Sharing one word with the target is not a hit (issue #620): is_employed
    # vs target is_default must not warn, while a column carrying the whole
    # target name, and the outcome-word check, still do.
    rng = np.random.default_rng(11)
    n = 400
    df = pd.DataFrame(
        {
            "is_employed": rng.integers(0, 2, n),
            "is_default_flag": rng.integers(0, 2, n),
            "chargeoff_amount": rng.uniform(0, 1000, n),
            "is_default": rng.integers(0, 2, n),
        }
    )

    report = check_leakage(df, "is_default")
    warned = {f.column for f in report.findings if f.code == "outcome_name"}

    assert "is_employed" not in warned
    assert {"is_default_flag", "chargeoff_amount"} <= warned


def test_outcome_name_matches_split_charge_off():
    rng = np.random.default_rng(12)
    n = 200
    df = pd.DataFrame(
        {
            "charge_off_amount": rng.uniform(0, 1000, n),
            "ChargeOffAmount": rng.uniform(0, 1000, n),
            "write_off_flag": rng.integers(0, 2, n),
            "chargeoff_amt": rng.uniform(0, 1000, n),
            "default": rng.integers(0, 2, n),
        }
    )

    report = check_leakage(df, "default")
    warned = {f.column for f in report.findings if f.code == "outcome_name"}

    assert {"charge_off_amount", "ChargeOffAmount", "write_off_flag", "chargeoff_amt"} <= warned


def test_outcome_name_ignores_unrelated_off():
    rng = np.random.default_rng(13)
    n = 200
    df = pd.DataFrame(
        {
            "payoff_ratio": rng.uniform(0, 1, n),
            "off_hours": rng.integers(0, 24, n),
            "default": rng.integers(0, 2, n),
        }
    )

    report = check_leakage(df, "default")
    warned = {f.column for f in report.findings if f.code == "outcome_name"}

    assert warned == set()


def test_numeric_time_column_does_not_flag_dates_as_future():
    df = pd.DataFrame(
        {
            "year": np.tile(np.arange(2015, 2020), 40),
            "approval_date": "2014-01-01",
            "x": np.linspace(0, 1, 200),
            "y": [0, 1] * 100,
        }
    )

    report = check_leakage(df, "y", time_column="year")

    assert not any(f.code == "future_dated_column" for f in report.findings)


def test_numeric_time_column_still_flags_time_proxy():
    df = pd.DataFrame(
        {
            "period": np.arange(100),
            "row_number": np.arange(100),
            "x": np.linspace(0, 1, 100),
            "y": [0, 1] * 50,
        }
    )

    report = check_leakage(df, "y", time_column="period")

    assert any(f.code == "time_proxy" and f.column == "row_number" for f in report.findings)


def test_check_leakage_clean_data_passes():
    df = credit_frame().drop(columns=LEAKS)
    report = check_leakage(df, "default", time_column="application_date")
    assert report.ok and report.findings == []


def test_check_leakage_copies_counters_and_missing_time():
    df = credit_frame(200).drop(columns=LEAKS)
    df["default_copy"] = df["default"].map({0: "no", 1: "yes"})
    df["row_number"] = np.arange(len(df))
    report = check_leakage(df, "default", time_column="application_date")
    codes = {(f.column, f.code, f.severity) for f in report.findings}
    assert ("default_copy", "target_copy", "error") in codes
    assert (
        "default_copy",
        "outcome_name",
        "warning",
    ) not in codes  # copy short-circuits
    assert ("row_number", "time_proxy", "warning") in codes

    no_time = check_leakage(df.drop(columns=["default_copy"]), "default")
    assert ("application_date", "missing_time_column") in {
        (f.column, f.code) for f in no_time.findings
    }


def test_check_leakage_continuous_target_and_declared_ids():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "customer_id": np.arange(300)})
    df["loss"] = df["x"] * 2 + rng.normal(scale=0.01, size=300)
    report = check_leakage(df, "loss")
    assert ("x", "target_proxy") in {(f.column, f.code) for f in report.errors}
    assert "customer_id" in report.columns_to_drop
    assert (
        "customer_id"
        not in check_leakage(df, "loss", id_columns=["customer_id"]).to_dict()["columns_to_drop"]
    )


def test_check_leakage_unknown_columns():
    with pytest.raises(GovernanceError) as err:
        check_leakage(pd.DataFrame({"a": [1]}), "y")
    assert err.value.code == "COLUMN_NOT_FOUND"


def test_check_leakage_rejects_string_id_columns():
    df = pd.DataFrame({"acct_id": np.arange(30), "x": np.linspace(0, 1, 30), "y": [0, 1] * 15})
    with pytest.raises(GovernanceError) as err:
        check_leakage(df, "y", id_columns="acct_id")
    assert err.value.code == "INVALID_ARGUMENT"
    assert '["acct_id"]' in str(err.value) or "['acct_id']" in str(err.value)

    report = check_leakage(df, "y", id_columns=["acct_id"])
    assert "acct_id" not in report.to_dict()["columns_to_drop"]


@pytest.mark.parametrize(
    ("proxy_error", "proxy_warning"),
    [
        (1.5, 1.2),
        (0.9, 0.95),
        (0.98, 0.0),
        (-0.1, -0.2),
    ],
)
def test_check_leakage_rejects_invalid_proxy_thresholds(proxy_error, proxy_warning):
    df = pd.DataFrame({"x": [0.0, 1.0], "y": [0, 1]})
    with pytest.raises(GovernanceError) as err:
        check_leakage(df, "y", proxy_error=proxy_error, proxy_warning=proxy_warning)
    assert err.value.code == "INVALID_ARGUMENT"
    assert str(proxy_warning) in str(err.value)
    assert str(proxy_error) in str(err.value)


def test_check_leakage_accepts_default_and_unit_proxy_thresholds():
    df = pd.DataFrame({"x": [0.0, 1.0], "y": [0, 1]})
    assert check_leakage(df, "y").ok
    assert check_leakage(df, "y", proxy_error=1.0, proxy_warning=1.0).ok


def test_check_leakage_missingness_proxy_flags_outcome_tracked_nulls():
    df = credit_frame(300).drop(columns=LEAKS)
    # Missing whenever default == 0, populated with repeated values when default == 1
    df["note_code"] = pd.Series(
        [f"c_{i % 5}" if d == 1 else None for i, d in enumerate(df["default"])],
        index=df.index,
    )
    report = check_leakage(df, "default", time_column="application_date")
    miss = [f for f in report.findings if f.code == "missingness_proxy"]
    assert len(miss) == 1
    assert miss[0].column == "note_code"
    assert miss[0].severity == "error"
    assert "separates the target almost perfectly" in miss[0].message
    assert "missingness_proxy" in report.to_dict()["checks_run"]
    assert "note_code" in report.columns_to_drop

    # Moderate missingness correlation (AUC between proxy_warning and proxy_error) -> warning
    rng = np.random.default_rng(123)
    df_warn = credit_frame(400).drop(columns=LEAKS)
    flip = rng.random(len(df_warn)) < 0.04
    is_missing = np.where(flip, df_warn["default"] == 1, df_warn["default"] == 0)
    df_warn["follow_up_code"] = pd.Series(
        [None if m else f"f_{i % 5}" for i, m in enumerate(is_missing)],
        index=df_warn.index,
    )
    warn_report = check_leakage(df_warn, "default", time_column="application_date")
    warn_miss = [f for f in warn_report.findings if f.code == "missingness_proxy"]
    assert len(warn_miss) == 1
    assert warn_miss[0].column == "follow_up_code"
    assert warn_miss[0].severity == "warning"
    assert "strongly separates the target" in warn_miss[0].message
    assert "almost perfectly" not in warn_miss[0].message

    # Columns with random/uncorrelated missingness are not flagged
    df_ok = credit_frame(300).drop(columns=LEAKS)
    df_ok["optional_note"] = pd.Series(
        ["ok" if r < 0.5 else None for r in rng.random(len(df_ok))],
        index=df_ok.index,
    )
    ok_report = check_leakage(df_ok, "default", time_column="application_date")
    assert ok_report.ok and ok_report.findings == []


def test_target_proxy_wording_matches_severity():
    y = np.array([0, 1] * 200)
    for scale, severity, phrase in (
        (0.01, "error", "separates the target almost perfectly"),
        (0.45, "warning", "strongly separates the target"),
    ):
        rng = np.random.default_rng(7)
        score = y.astype(float) + rng.normal(0, scale, len(y))
        df = pd.DataFrame({"default": y, "score": score})
        proxies = [f for f in check_leakage(df, "default").findings if f.code == "target_proxy"]
        assert len(proxies) == 1
        assert proxies[0].severity == severity
        assert phrase in proxies[0].message
        if severity == "warning":
            assert "almost perfectly" not in proxies[0].message


# ------------------------------------------------------------- experiment


@pytest.fixture
def credit_csv(tmp_path: Path) -> Path:
    path = tmp_path / "credit.csv"
    credit_frame().to_csv(path, index=False)
    return path


def test_start_requires_a_holdout_for_time_ordered_data(tmp_path: Path, credit_csv: Path):
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(GovernanceError) as err:
        GovernedExperiment.start(
            credit_csv, "default", time_column="application_date", workspace=ws
        )
    assert err.value.code == "HOLDOUT_REQUIRED"
    with pytest.raises(GovernanceError) as err:
        GovernedExperiment.start(credit_csv, "default", holdout_start="2019-06-01", workspace=ws)
    assert err.value.code == "TIME_COLUMN_REQUIRED"
    with pytest.raises(GovernanceError) as err:
        GovernedExperiment.start(
            credit_csv,
            "default",
            time_column="application_date",
            holdout_start="2030-01-01",
            workspace=ws,
        )
    assert err.value.code == "INVALID_HOLDOUT_WINDOW"
    with pytest.raises(GovernanceError) as err:
        GovernedExperiment("missing", ws)
    assert err.value.code == "UNKNOWN_EXPERIMENT"


def test_governed_flow(tmp_path: Path, credit_csv: Path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        credit_csv,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    assert exp.spec["holdout"]["rows"] == 66 and exp.spec["development_rows"] == 334
    assert [e["experiment_id"] for e in list_experiments(ws)] == [exp.experiment_id]

    report = exp.check_leakage()
    assert report.columns_to_drop == LEAKS

    with pytest.raises(LeakageError) as blocked:
        exp.fit(n_trials=1)
    assert blocked.value.report.columns_to_drop == LEAKS
    assert not list(ws.models_dir.iterdir())  # nothing was trained

    fit = exp.fit(
        n_trials=2,
        n_splits=2,
        drop_columns=["chargeoff_amount", "closed_date"],
        acknowledged={"loan_id": "test: identifier kept on purpose"},
    )
    assert fit["ok"] and fit["after_unseal"] is False
    assert "loan_id" in fit["features"] and "chargeoff_amount" not in fit["features"]
    assert "application_date" not in fit["features"]

    # The trainer saw development rows only.
    trained = ws.get_model(fit["model_id"])
    assert trained["n_rows"] == 334
    period = trained["validation"]["holdout_period"]
    assert period is None or str(period[1]) < "2019-12-01"

    with pytest.raises(HoldoutSealedError):
        exp.evaluate_holdout(fit["model_id"])
    with pytest.raises(GovernanceError) as err:
        exp.unseal("not-a-model", "x")
    assert err.value.code == "UNKNOWN_MODEL"

    unsealed = exp.unseal(fit["model_id"], "only candidate")
    assert unsealed["metrics"]["rows"] == 66 and 0 <= unsealed["metrics"]["roc_auc"] <= 1
    with pytest.raises(HoldoutAlreadyUnsealedError):
        exp.unseal(fit["model_id"], "again")

    second = exp.fit(n_trials=1, n_splits=2, drop_columns=LEAKS)
    assert second["after_unseal"] is True

    summary = exp.report()
    assert summary["counts"] == {
        "fits": 2,
        "fit_attempts": 3,
        "trials": 3,
        "leakage_checks": 4,
        "holdout_evaluations": 1,
    }
    trials = exp.ledger.entries("trial")
    assert len(trials) == 3
    assert all(t["state"] == "complete" for t in trials)
    assert all(t["params"]["max_depth"] >= 3 for t in trials)
    assert all(np.isfinite(t["value"]) for t in trials)
    for fit_summary in summary["fits"]:
        values = [t["value"] for t in trials if t["fit"] == fit_summary["fit"]]
        assert fit_summary["trial_scores"] == {
            "count": len(values),
            "min": min(values),
            "median": float(np.median(values)),
            "max": max(values),
        }
    assert summary["holdout"]["state"] == "unsealed"
    assert summary["holdout"]["fits_after_unseal"] == 1
    assert summary["ledger_intact"]
    assert any("after the holdout was unsealed" in n for n in summary["notes"])

    card = exp.model_card(fit["model_id"])
    assert "## Governance" in card["markdown"]
    assert "fit 1 of 2 completed fits (3 attempts, 3 hyperparameter trials)" in card["markdown"]
    assert "identifier kept on purpose" in card["markdown"]
    assert "| roc_auc |" in card["markdown"]
    assert Path(card["path"]).exists() and Path(card["inventory_path"]).exists()
    gov = json.loads(Path(card["inventory_path"]).read_text())["governance"]
    assert gov["trials_in_experiment"] == 3
    assert gov["holdout"]["unsealed_for"] == fit["model_id"]


def test_trial_score_summary_ignores_legacy_and_incomplete_trials(tmp_path: Path, credit_csv: Path):
    exp = GovernedExperiment.start(credit_csv, "default", workspace=Workspace(tmp_path / "ws"))
    # Old ledgers have no score or trial state; they must remain readable.
    exp.ledger.append("trial", fit=1, trial=1, best_value=0.9)
    exp.ledger.append("fit", fit=1, model_id="legacy", params={"n_trials": 1})

    for number, (state, value) in enumerate(
        [
            ("complete", -2.0),
            ("pruned", 10.0),
            ("fail", None),
            ("complete", float("inf")),
            ("complete", -4.0),
        ],
        start=1,
    ):
        exp.ledger.append("trial", fit=2, trial=number, state=state, value=value, params={})
    exp.ledger.append("fit", fit=2, model_id="new", params={"n_trials": 5})

    report = exp.report()
    assert report["fits"][0]["trial_scores"] == {
        "count": 0,
        "min": None,
        "median": None,
        "max": None,
    }
    assert report["fits"][1]["trial_scores"] == {
        "count": 2,
        "min": -4.0,
        "median": -3.0,
        "max": -2.0,
    }
    assert report["counts"]["trials"] == 6
    assert report["ledger_intact"]
    json.dumps(report, allow_nan=False)


def test_list_experiments_ledger_intact(tmp_path: Path, credit_csv: Path):
    ws = Workspace(tmp_path / "ws")

    # 1. Fresh experiment with intact ledger
    exp1 = GovernedExperiment.start(credit_csv, "default", workspace=ws)
    listing1 = {e["experiment_id"]: e for e in list_experiments(ws, include_status=True)}
    assert listing1[exp1.experiment_id]["ledger_intact"] is True

    # 2. Tampered ledger (edit one line in ledger.jsonl)
    ledger_path = exp1.ledger.path
    text = ledger_path.read_text(encoding="utf-8")
    lines = text.strip().splitlines()
    entry = json.loads(lines[0])
    entry["event"] = "tampered_event"
    lines[0] = json.dumps(entry)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    listing2 = {e["experiment_id"]: e for e in list_experiments(ws, include_status=True)}
    assert listing2[exp1.experiment_id]["ledger_intact"] is False

    # 3. A valid JSON value that is not an object must not hide other experiments.
    exp2 = GovernedExperiment.start(credit_csv, "default", workspace=ws)
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write("[]\n")
    listing3 = {e["experiment_id"]: e for e in list_experiments(ws, include_status=True)}
    assert set(listing3) == {exp1.experiment_id, exp2.experiment_id}
    assert listing3[exp1.experiment_id]["ledger_intact"] is False
    assert listing3[exp2.experiment_id]["ledger_intact"] is True

    # 4. Experiment with no ledger at all (ledger.jsonl missing)
    ledger_path.unlink()
    listing4 = {e["experiment_id"]: e for e in list_experiments(ws, include_status=True)}
    assert listing4[exp1.experiment_id]["ledger_intact"] is False


def test_governed_card_distinguishes_development_from_holdout(tmp_path: Path, credit_csv: Path):
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        credit_csv,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    model = exp.fit(n_trials=1, n_splits=2, drop_columns=LEAKS)["model_id"]

    def performance(model_id: str) -> str:
        card = exp.model_card(model_id, limitations=["Check the out-of-time holdout."])
        text = card["markdown"]
        assert Path(card["path"]).read_text(encoding="utf-8") == text
        training, rest = text.split("## Performance Metrics\n")
        assert "a development validation slice of the most recent" in training
        assert "**Development slice:**" in training
        assert "**Development validation size:** 20.0%" in training
        assert "## Probability calibration (development slice)" in rest
        assert "## Score bands (development slice)" in rest
        assert "an out-of-time holdout" not in training
        assert "Check the out-of-time holdout." in rest
        metrics = rest.split("\n## ", 1)[0]
        assert "### Development validation slice\n" in metrics
        assert "### Out-of-time holdout" not in metrics
        assert "### Walk-forward" in metrics
        return metrics

    assert "out-of-time holdout is sealed" in performance(model)
    standalone = ws.models_dir / model / "model_card.md"
    original = standalone.read_text()
    assert "### Out-of-time holdout" in original
    assert "## Probability calibration (holdout)" in original
    assert "## Score bands (holdout)" in original
    assert "## Governance" not in original

    other = exp.fit(n_trials=1, n_splits=2, drop_columns=LEAKS)["model_id"]
    exp.unseal(model, "Selected on development metrics")
    assert "[Governance](#governance)" in performance(model)
    assert "another model" in performance(other)
    assert exp.report()["counts"]["holdout_evaluations"] == 1
    assert standalone.read_text() == original
    assert (
        ws.model_card(model, limitations=["Check the out-of-time holdout."])["markdown"] == original
    )


def test_governed_card_without_a_holdout(tmp_path: Path, credit_csv: Path):
    exp = GovernedExperiment.start(credit_csv, "default", workspace=Workspace(tmp_path / "ws"))
    fit = exp.fit(n_trials=1, drop_columns=[*LEAKS, "application_date"])
    text = exp.model_card(fit["model_id"])["markdown"]
    metrics = text.split("## Performance Metrics\n")[1].split("\n## ", 1)[0]
    assert "### Development validation slice" in metrics
    assert "No out-of-time holdout was declared" in metrics
    assert "sealed" not in metrics


def test_fit_refuses_changed_data_and_reserved_arguments(tmp_path: Path, credit_csv: Path):
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        credit_csv, "default", id_columns=["loan_id"], workspace=ws, name="random-split"
    )
    assert exp.holdout is None
    with pytest.raises(GovernanceError) as err:
        exp.fit(time_column="x")
    assert err.value.code == "INVALID_ARGUMENT"
    with pytest.raises(GovernanceError) as err:
        exp.fit(drop_columns=["default"])
    assert err.value.code == "INVALID_DROP"
    with pytest.raises(GovernanceError) as err:
        exp.unseal("m", "x")
    assert err.value.code == "NO_HOLDOUT"

    df = pd.read_csv(credit_csv)
    df.loc[0, "income"] += 1
    df.to_csv(credit_csv, index=False)
    with pytest.raises(GovernanceError) as err:
        exp.fit(n_trials=1)
    assert err.value.code == "DATA_CHANGED"


def test_governed_groups_only_use_the_selected_models_unsealed_rows(tmp_path: Path):
    frame = credit_frame()
    frame["default"] = frame["default"].map({0: "no", 1: "yes"})
    frame["region"] = "dev_" + frame["default"]
    frame.loc[334:, "region"] = ["new_group"] * 34 + ["other"] * 30 + ["tiny"] * 2
    path = tmp_path / "credit.csv"
    frame.to_csv(path, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        path,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    groups = ["region"]
    # A proxy reserved for evaluation must not excuse a leak in an actual feature.
    check = exp.check_leakage(evaluation_only_columns=groups)
    assert check.columns_to_drop == LEAKS
    assert any(f.column == "region" for f in check.warnings)
    with pytest.raises(LeakageError) as blocked:
        exp.fit(n_trials=1, evaluation_only_columns=groups)
    assert blocked.value.report.columns_to_drop == LEAKS

    params = dict(n_trials=1, n_splits=2, drop_columns=LEAKS, evaluation_only_columns=groups)
    fit = exp.fit(**params, min_group_size=30)
    model = fit["model_id"]
    assert "region" not in fit["features"] and "region" not in ws.get_model(model)["input_columns"]
    cached = pd.read_csv(next((exp.dir / "data").glob("*.csv")))
    assert "region" not in cached and cached["application_date"].max() < "2019-12-01"
    assert any(w["column"] == "region" for w in fit["leakage_warnings"])
    assert "Holdout group metrics" not in exp.model_card(model)["markdown"]
    assert not (ws.models_dir / model / "model_card.groups.md").exists()
    other = exp.fit(**params, min_group_size=40)["model_id"]

    exp.unseal(model, "First candidate selected on development metrics")
    trainer = ws.load_trainer(model)
    rows = frame.iloc[334:368]
    scores = trainer.predict_proba(rows[ws.get_model(model)["input_columns"]])[:, 1]
    rate = (scores > 0.5).mean()
    # Reopening the card must use the recorded aggregates, not evaluate the holdout again.
    exp = GovernedExperiment(exp.experiment_id, ws)
    card = exp.model_card(model)
    assert f"| new_group | 34 | {rate:.4f} |" in card["markdown"]
    assert "| other | 30 |" in card["markdown"]
    assert "Positive class: yes" in card["markdown"]
    assert "tiny" not in card["markdown"] and "dev_yes" not in card["markdown"]
    assert "new_group" not in json.dumps(exp.model_card(other))
    assert exp.report()["counts"]["holdout_evaluations"] == 1
    assert exp.ledger.verify() == []


def test_governed_group_options_require_valid_columns_and_a_window(
    credit_csv: Path, tmp_path: Path
):
    ws = Workspace(tmp_path / "ws")
    plain = GovernedExperiment.start(credit_csv, "default", workspace=ws)
    with pytest.raises(GovernanceError) as err:
        plain.fit(evaluation_only_columns=["region"])
    assert err.value.code == "NO_HOLDOUT"
    exp = GovernedExperiment.start(
        credit_csv,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        workspace=ws,
    )
    for columns in [
        ["default"],
        ["application_date"],
        ["missing"],
        ["region", "region"],
    ]:
        with pytest.raises(GovernanceError, match="evaluation_only_columns"):
            exp.fit(evaluation_only_columns=columns)
    for size in (1, True, 2.5):
        with pytest.raises(GovernanceError, match="min_group_size"):
            exp.fit(evaluation_only_columns=["region"], min_group_size=size)
    with pytest.raises(GovernanceError, match="binary classification"):
        exp.fit(evaluation_only_columns=["region"], metric="rmse")
    assert exp.report()["counts"]["fit_attempts"] == 0


@pytest.mark.parametrize("strict", [False, True])
def test_governed_entity_overlap(tmp_path, strict):
    df = credit_frame().drop(columns=LEAKS)
    # One distinct account per development row; two distinct non-missing IDs
    # in the bounded holdout, of which one also appeared before the boundary.
    df["account"] = [f"dev-{i}" for i in range(len(df))]
    df.loc[334:339, "account"] = ["dev-0", "new", "new", "new", None, "dev-0"]
    df.loc[340:, "account"] = "dev-1"  # rows after the end do not participate
    data = tmp_path / "panel.csv"
    df.to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        entity_column="account",
        entity_disjoint=strict,
        holdout_start="2019-12-01",
        holdout_end="2019-12-06",
        workspace=ws,
    )
    exp = GovernedExperiment(exp.experiment_id, ws)
    summary = exp.report()["holdout"]["entity_overlap"]
    assert summary["overlap_count"] == 1
    assert summary["holdout_entities"] == 2
    assert summary["share"] == 0.5
    (finding,) = (f for f in exp.check_leakage().findings if f.code == "entity_overlap")
    assert finding.severity == ("error" if strict else "warning")
    if strict:
        assert "account" not in exp.check_leakage().columns_to_drop
        with pytest.raises(LeakageError):
            exp.fit(n_trials=1, acknowledged={"account": "known population"})
        assert exp.ledger.counts()["fit_blocked"] == 1
    else:
        fit = exp.fit(n_trials=1, n_splits=2)
        assert "account" not in fit["features"]
        card = exp.model_card(fit["model_id"])
        assert "not feature similarity" in card["markdown"]
        assert card["inventory"]["governance"]["holdout"]["entity_overlap"] == summary
    assert exp.report()["counts"]["holdout_evaluations"] == 0


@pytest.mark.parametrize("ids, expected_share", [(["new", "new"], 0.0), ([None, None], None)])
def test_governed_no_known_entity_overlap(tmp_path, ids, expected_share):
    df = credit_frame(20)
    df["account"] = ["old"] * 18 + ids
    data = tmp_path / "panel.csv"
    df.to_csv(data, index=False)
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-01-19",
        entity_column="account",
        entity_disjoint=True,
        workspace=Workspace(tmp_path / "ws"),
    )
    overlap = exp.report()["holdout"]["entity_overlap"]
    assert overlap["overlap_count"] == 0
    assert overlap["share"] == expected_share
    assert not any(f.code == "entity_overlap" for f in exp.check_leakage().findings)


# ----------------------------------------------------------- availability


def _availability_experiment(tmp_path: Path, availability: dict | None) -> GovernedExperiment:
    data = tmp_path / "credit.csv"
    credit_frame().drop(columns=LEAKS).to_csv(data, index=False)
    ws = Workspace(tmp_path / "ws")
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-12-01",
        availability=availability,
        workspace=ws,
    )
    return GovernedExperiment(exp.experiment_id, ws)


def _availability_findings(report) -> list[tuple[str, str, str]]:
    return [(f.code, f.severity, f.column) for f in report.findings if "availab" in f.code]


@pytest.mark.parametrize(
    "lag, blocked",
    [
        ("P0D", False),
        ("PT0S", False),
        ("P0Y0M0DT0H", False),
        ("PT1S", True),
        ("P10D", True),
        ("P2W", True),
        ("P1M", True),
        ("P1Y", True),
        ("P0DT12H", True),
    ],
)
def test_check_leakage_blocks_any_positive_availability_lag(lag, blocked):
    df = credit_frame()[["application_date", "income", "default"]]
    report = check_leakage(
        df, "default", time_column="application_date", availability={"income": lag}
    )
    expected = [("available_after_decision", "error", "income")] if blocked else []
    assert _availability_findings(report) == expected
    assert {"available_after_decision", "undeclared_availability"} <= set(report.checks_run)


def test_check_leakage_warns_once_per_undeclared_column():
    df = credit_frame().drop(columns=LEAKS)
    kwargs = {"time_column": "application_date"}
    report = check_leakage(df, "default", availability={"income": "P0D"}, **kwargs)
    assert _availability_findings(report) == [
        ("undeclared_availability", "warning", column)
        for column in ("late_payments", "region", "utilization_rate")
    ]
    assert report.ok

    undeclared = check_leakage(df, "default", **kwargs)
    assert _availability_findings(undeclared) == []
    assert "undeclared_availability" not in undeclared.checks_run


@pytest.mark.parametrize(
    "value", ["", "P", "PT", "P1DT", "30D", "-P1D", "P1.5D", "p1d", "P1D\n", 30, None]
)
def test_availability_rejects_values_that_are_not_iso_durations(value):
    with pytest.raises(GovernanceError, match="'income' must be an ISO 8601 duration") as err:
        check_leakage(
            credit_frame(),
            "default",
            time_column="application_date",
            availability={"income": value},
        )
    assert err.value.code == "INVALID_ARGUMENT"


def test_check_leakage_rejects_unusable_availability_arguments():
    df = credit_frame()
    with pytest.raises(GovernanceError) as err:
        check_leakage(df, "default", availability={"income": "P0D"})
    assert err.value.code == "TIME_COLUMN_REQUIRED"
    with pytest.raises(GovernanceError) as err:
        check_leakage(df, "default", time_column="application_date", availability=["income"])
    assert err.value.code == "INVALID_ARGUMENT"


@pytest.mark.parametrize(
    "overrides, code",
    [
        ({"availability": {"missing": "P0D"}}, "COLUMN_NOT_FOUND"),
        ({"availability": {"default": "P90D"}}, "INVALID_ARGUMENT"),
        ({"availability": {"application_date": "P0D"}}, "INVALID_ARGUMENT"),
        ({"availability": {"income": "soon"}}, "INVALID_ARGUMENT"),
        ({"time_column": None, "holdout_start": None}, "TIME_COLUMN_REQUIRED"),
    ],
)
def test_start_rejects_bad_availability(tmp_path: Path, credit_csv: Path, overrides, code):
    ws = Workspace(tmp_path / "ws")
    kwargs = {
        "time_column": "application_date",
        "holdout_start": "2019-12-01",
        "availability": {"income": "P0D"},
        **overrides,
    }
    with pytest.raises(GovernanceError) as err:
        GovernedExperiment.start(credit_csv, "default", workspace=ws, **kwargs)
    assert err.value.code == code
    assert list_experiments(ws) == []


@pytest.mark.parametrize(
    "id_columns,bad",
    [
        (["default"], "default"),
        (["application_date"], "application_date"),
    ],
)
def test_start_rejects_target_or_time_in_id_columns(
    tmp_path: Path, credit_csv: Path, id_columns: list[str], bad: str
):
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(GovernanceError) as err:
        GovernedExperiment.start(
            credit_csv,
            "default",
            time_column="application_date",
            holdout_start="2019-12-01",
            id_columns=id_columns,
            workspace=ws,
        )
    assert err.value.code == "INVALID_ARGUMENT"
    assert bad in str(err.value)
    assert list_experiments(ws) == []


def test_start_materializes_id_columns_iterator(tmp_path: Path, credit_csv: Path):
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(GovernanceError) as err:
        GovernedExperiment.start(
            credit_csv,
            "default",
            time_column="application_date",
            holdout_start="2019-12-01",
            id_columns=(c for c in ["missing_col"]),
            workspace=ws,
        )
    assert err.value.code == "COLUMN_NOT_FOUND"
    assert list_experiments(ws) == []


def test_governed_fit_blocks_late_columns_whatever_the_gap(tmp_path: Path):
    availability = {"income": "P30D", "utilization_rate": "P0D", "late_payments": "P0D"}
    exp = _availability_experiment(tmp_path, availability)
    assert exp.spec["availability"] == availability
    assert exp.ledger.entries("experiment_started")[0]["availability"] == availability

    for gap in ({}, {"gap": 10}, {"gap": "60D"}):
        with pytest.raises(LeakageError) as err:
            exp.fit(n_trials=1, n_splits=2, **gap)
        assert err.value.code == "LEAKAGE_DETECTED"
        (finding,) = err.value.details["findings"]
        assert (finding["code"], finding["column"]) == ("available_after_decision", "income")
        assert finding["evidence"] == {"availability": "P30D"}
    assert exp.report()["counts"]["fits"] == 0
    assert len(exp.ledger.entries("fit_blocked")) == 3
    assert {
        "code": "available_after_decision",
        "severity": "error",
        "column": "income",
    } in exp.ledger.entries("leakage_check")[-1]["findings"]

    assert exp.check_leakage().columns_to_drop == ["income"]
    fit = exp.fit(n_trials=1, n_splits=2, drop_columns=["income"])
    assert "income" not in fit["features"]
    assert [
        f["column"] for f in fit["leakage_warnings"] if f["code"] == "undeclared_availability"
    ] == ["region"]

    card = exp.model_card(fit["model_id"])
    assert (
        "- Declared availability after `application_date`: `income` P30D, "
        "`utilization_rate` P0D, `late_payments` P0D\n" in card["markdown"]
    )
    assert card["inventory"]["governance"]["availability"] == availability
    assert "undeclared_availability on `region` (warning)" in card["markdown"]

    accepted = exp.fit(n_trials=1, n_splits=2, acknowledged={"income": "only scores past rows"})
    assert "income" in accepted["features"]
    markdown = exp.model_card(accepted["model_id"])["markdown"]
    assert "Leakage finding on `income` acknowledged: only scores past rows" in markdown
    assert "available_after_decision on `income` (error)" in markdown
    assert exp.holdout.is_sealed
    assert exp.report()["counts"]["holdout_evaluations"] == 0


def test_fit_rejects_acknowledgements_without_a_matching_finding(tmp_path: Path):
    exp = _availability_experiment(tmp_path, {"income": "P30D"})
    for acknowledged, message in (
        ({"incme": "checked"}, "Cannot acknowledge `incme`"),
        ({"income": "   "}, "Acknowledging `income` needs a reason"),
    ):
        with pytest.raises(GovernanceError, match=message) as err:
            exp.fit(n_trials=1, n_splits=2, acknowledged=acknowledged)
        assert err.value.code == "INVALID_ARGUMENT"
    assert exp.report()["counts"]["fits"] == 0
    assert exp.ledger.entries("fit_blocked") == []


def test_availability_is_optional_and_missing_from_older_experiments(tmp_path: Path):
    exp = _availability_experiment(tmp_path, None)
    spec_path = exp.dir / "experiment.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    del spec["availability"]  # as written before availability existed
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    exp = GovernedExperiment(exp.experiment_id, exp.workspace)
    assert _availability_findings(exp.check_leakage()) == []
    fit = exp.fit(n_trials=1, n_splits=2)
    assert "Declared availability" not in exp.model_card(fit["model_id"])["markdown"]


def test_late_evaluation_only_column_does_not_block_a_fit(tmp_path: Path):
    exp = _availability_experiment(tmp_path, {"region": "P1M"})
    assert not exp.check_leakage().ok
    report = exp.check_leakage(evaluation_only_columns=["region"])
    assert report.ok
    assert ("available_after_decision", "warning", "region") in _availability_findings(report)


@pytest.mark.parametrize(
    "reserved_key",
    ["format", "seq", "event", "recorded_at", "prev_sha256", "entry_sha256"],
)
def test_ledger_append_rejects_reserved_fields(tmp_path: Path, reserved_key: str):
    ledger = ExperimentLedger(tmp_path / "ledger.jsonl")
    ledger.append("fit", model_id="m1")
    with pytest.raises(ValueError, match=reserved_key):
        ledger.append("trial", **{reserved_key: "override"})
    assert ledger.verify() == []
    assert len(ledger.entries()) == 1


def test_ledger_append_accepts_event_as_keyword_argument(tmp_path: Path):
    ledger = ExperimentLedger(tmp_path / "ledger.jsonl")
    entry = ledger.append(event="fit", model_id="m1")
    assert entry["event"] == "fit"
    assert entry["model_id"] == "m1"
    assert ledger.verify() == []
    assert len(ledger.entries("fit")) == 1
