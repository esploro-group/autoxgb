"""Tests for scripts/check_npm_audit.py using synthetic audit output."""

import importlib.util
import json
from datetime import date
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_npm_audit.py"
SPEC = importlib.util.spec_from_file_location("check_npm_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
check_npm_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_npm_audit)

AUDIT = {
    "vulnerabilities": {
        "example-lib": {
            "severity": "high",
            "via": [{"url": "https://github.com/advisories/GHSA-abcd-efgh-ijkl"}],
        },
        "quiet-lib": {"severity": "moderate", "via": []},
    },
    "metadata": {"vulnerabilities": {"high": 1, "moderate": 1}},
}


def test_unaccepted_high_advisory_blocks():
    findings = check_npm_audit.blocking_findings(AUDIT, set())
    assert findings == ["example-lib: high (GHSA-ABCD-EFGH-IJKL)"]


def test_accepted_advisory_passes():
    accepted = {"GHSA-ABCD-EFGH-IJKL"}
    assert check_npm_audit.blocking_findings(AUDIT, accepted) == []


def test_accepted_file_skips_expired_and_python_entries(tmp_path):
    accepted_file = tmp_path / "accepted.txt"
    accepted_file.write_text(
        "# comment\n"
        "npm:GHSA-abcd-efgh-ijkl,not reachable,2999-01-31\n"
        "npm:GHSA-mnop-qrst-uvwx,expired entry,2000-01-31\n"
        "PYSEC-0000-1,python entry,2999-01-31\n",
        encoding="utf-8",
    )
    accepted = check_npm_audit.accepted_advisories(accepted_file, date(2026, 12, 25))
    assert accepted == {"GHSA-ABCD-EFGH-IJKL"}


def test_main_exit_codes(tmp_path):
    audit_file = tmp_path / "audit.json"
    audit_file.write_text(json.dumps(AUDIT), encoding="utf-8")
    accepted_file = tmp_path / "accepted.txt"
    accepted_file.write_text("", encoding="utf-8")
    argv = ["check_npm_audit.py", str(audit_file), str(accepted_file)]
    assert check_npm_audit.main(argv) == 1
    accepted_file.write_text("npm:GHSA-abcd-efgh-ijkl,not reachable,2999-01-31\n", encoding="utf-8")
    assert check_npm_audit.main(argv) == 0


def test_main_rejects_output_without_metadata(tmp_path):
    audit_file = tmp_path / "audit.json"
    audit_file.write_text(json.dumps({"vulnerabilities": {}}), encoding="utf-8")
    accepted_file = tmp_path / "accepted.txt"
    accepted_file.write_text("", encoding="utf-8")
    argv = ["check_npm_audit.py", str(audit_file), str(accepted_file)]
    assert check_npm_audit.main(argv) == 2
    audit_file.write_text("not json", encoding="utf-8")
    assert check_npm_audit.main(argv) == 2


def test_main_rejects_audit_error_output(tmp_path):
    audit_file = tmp_path / "audit.json"
    audit_file.write_text(json.dumps({"error": {"code": "ENOAUDIT"}}), encoding="utf-8")
    accepted_file = tmp_path / "accepted.txt"
    accepted_file.write_text("", encoding="utf-8")
    argv = ["check_npm_audit.py", str(audit_file), str(accepted_file)]
    assert check_npm_audit.main(argv) == 2


def test_accepted_entry_needs_a_reason(tmp_path):
    accepted_file = tmp_path / "accepted.txt"
    accepted_file.write_text("npm:GHSA-abcd-efgh-ijkl,,2999-01-31\n", encoding="utf-8")
    accepted = check_npm_audit.accepted_advisories(accepted_file, date(2026, 12, 25))
    assert accepted == set()
