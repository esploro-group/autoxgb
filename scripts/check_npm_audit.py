"""Fail when npm audit reports an unaccepted high or critical advisory.

Usage: check_npm_audit.py AUDIT_JSON ACCEPTED_FILE

The accepted file holds one entry per line as
``npm:GHSA-xxxx-yyyy-zzzz,reason,YYYY-MM-DD`` where the date is the expiry
date. Expired entries no longer apply, matching the pip-audit handling in
the dependency audit workflow.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

BLOCKING_SEVERITIES = {"high", "critical"}
GHSA_PATTERN = re.compile(r"GHSA-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4}", re.IGNORECASE)


def accepted_advisories(path: Path, today: date) -> set[str]:
    accepted: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[0].startswith("npm:"):
            continue
        if not GHSA_PATTERN.fullmatch(parts[0][len("npm:") :]):
            continue
        if not ",".join(parts[1:-1]).strip():
            continue
        try:
            expiry = date.fromisoformat(parts[-1])
        except ValueError:
            continue
        if expiry > today:
            accepted.add(parts[0][len("npm:") :].upper())
    return accepted


def advisory_ids(vulnerability: dict) -> set[str]:
    ids: set[str] = set()
    for entry in vulnerability.get("via", []):
        if isinstance(entry, dict):
            for value in entry.values():
                if isinstance(value, str):
                    ids.update(match.upper() for match in GHSA_PATTERN.findall(value))
    return ids


def blocking_findings(audit: dict, accepted: set[str]) -> list[str]:
    findings: list[str] = []
    for name, vulnerability in sorted(audit.get("vulnerabilities", {}).items()):
        severity = str(vulnerability.get("severity", "")).lower()
        if severity not in BLOCKING_SEVERITIES:
            continue
        ids = advisory_ids(vulnerability)
        if ids and ids <= accepted:
            continue
        label = ", ".join(sorted(ids)) if ids else "no GHSA id in audit output"
        findings.append(f"{name}: {severity} ({label})")
    return findings


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    try:
        audit = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("npm audit output was not readable JSON.", file=sys.stderr)
        return 2
    metadata = audit.get("metadata") if isinstance(audit, dict) else None
    if (
        not isinstance(audit, dict)
        or "error" in audit
        or not isinstance(audit.get("vulnerabilities"), dict)
        or not isinstance(metadata, dict)
        or not isinstance(metadata.get("vulnerabilities"), dict)
    ):
        print("npm audit output did not contain a vulnerabilities report.", file=sys.stderr)
        return 2
    accepted = accepted_advisories(Path(argv[2]), date.today())
    findings = blocking_findings(audit, accepted)
    if findings:
        print("Unaccepted high or critical Studio npm advisories:")
        for finding in findings:
            print(f"  {finding}")
        print("Fix the dependency or record an accepted advisory with a reason")
        print("and an expiry date in .github/pip-audit-ignore.txt.")
        return 1
    print("No unaccepted high or critical Studio npm advisories.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
