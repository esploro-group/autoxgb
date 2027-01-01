"""An append-only experiment ledger stored as JSON lines.

Every fit attempt, hyperparameter trial, leakage check and holdout event is one
line in ``ledger.jsonl``. Each entry carries the SHA-256 of the previous entry,
so an edit or a deleted line in the middle of the file shows up in
:meth:`ExperimentLedger.verify`. The chain makes accidental or casual edits
visible; it is not a signature, and anyone who can write the file can rebuild it.

The point of the ledger is disclosure: a validation score means less after 200
fits than after one, and the ledger is where that count comes from.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from autoxgb.training.manifest import _fingerprint

LEDGER_FORMAT = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _plain(value: Any) -> Any:
    from autoxgb.workspace import _jsonable

    return _jsonable(value)


def data_fingerprint(frame: pd.DataFrame) -> dict[str, Any]:
    """Describe a data frame by content hash, shape and ordered column names.

    The hash covers the schema and every row value (not the index), so two frames
    with the same fingerprint hold the same data in the same order.
    """
    return {
        "sha256": _fingerprint(frame),
        "n_rows": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "columns": [str(c) for c in frame.columns],
    }


def _entry_hash(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ExperimentLedger:
    """Append-only JSON-lines record of one experiment.

    Args:
        path: The ``ledger.jsonl`` file. Its parent directory is created on the
            first append.
    """

    _RESERVED_FIELDS = frozenset(
        {"format", "seq", "event", "recorded_at", "prev_sha256", "entry_sha256"}
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, *args: Any, **fields: Any) -> dict[str, Any]:
        """Write one entry and return it, with ``seq`` and the hash chain filled in."""
        if args:
            if len(args) > 1:
                raise TypeError(
                    "ExperimentLedger.append() takes 1 positional argument"
                    f" but {len(args)} were given"
                )
            event = args[0]
        elif "event" in fields:
            event = fields.pop("event")
        else:
            raise TypeError(
                "ExperimentLedger.append() missing 1 required positional argument: 'event'"
            )
        reserved = sorted(self._RESERVED_FIELDS.intersection(fields))
        if reserved:
            raise ValueError(
                f"ExperimentLedger.append cannot accept reserved field(s): {', '.join(reserved)}"
            )
        with self._lock:
            entries = self.entries()
            entry: dict[str, Any] = {
                "format": LEDGER_FORMAT,
                "seq": len(entries) + 1,
                "event": event,
                "recorded_at": _now(),
                **_plain(fields),
                "prev_sha256": entries[-1]["entry_sha256"] if entries else None,
            }
            entry["entry_sha256"] = _entry_hash(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry, sort_keys=True, allow_nan=False)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            return entry

    def entries(self, event: str | None = None) -> list[dict[str, Any]]:
        """All entries in order, or only those of one event type.

        Raise ValueError with the ledger path and entry number for damaged entries.
        """
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as fh:
            entry_no = 0
            for line in fh:
                if not line.strip():
                    continue
                entry_no += 1
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{self.path}: entry {entry_no}: not valid JSON") from exc
                if not isinstance(parsed, dict):
                    raise ValueError(f"{self.path}: entry {entry_no}: not a JSON object")
                out.append(parsed)
        if event is not None:
            out = [e for e in out if e.get("event") == event]
        return out

    def verify(self, entries: list[dict[str, Any]] | None = None) -> list[str]:
        """Return a list of problems with the hash chain; empty means intact."""
        problems = []
        prev = None
        if entries is None:
            indexed_entries: list[tuple[int, dict[str, Any]]] = []
            if self.path.exists():
                with self.path.open(encoding="utf-8") as fh:
                    entry_no = 0
                    for line in fh:
                        if not line.strip():
                            continue
                        entry_no += 1
                        try:
                            parsed = json.loads(line)
                        except json.JSONDecodeError:
                            problems.append(f"entry {entry_no}: line is not valid JSON")
                            continue
                        if not isinstance(parsed, dict):
                            problems.append(f"entry {entry_no}: entry is not a JSON object")
                            continue
                        indexed_entries.append((entry_no, parsed))
        else:
            indexed_entries = list(enumerate(entries, start=1))
        for i, entry in indexed_entries:
            if entry.get("seq") != i:
                problems.append(f"entry {i}: seq is {entry.get('seq')!r}, expected {i}")
            if entry.get("prev_sha256") != prev:
                problems.append(f"entry {i}: prev_sha256 does not match entry {i - 1}")
            if entry.get("entry_sha256") != _entry_hash(entry):
                problems.append(f"entry {i}: content does not match entry_sha256")
            prev = entry.get("entry_sha256")
        return problems

    def counts(self, entries: list[dict[str, Any]] | None = None) -> dict[str, int]:
        """Number of entries per event type."""
        all_entries = self.entries() if entries is None else entries
        return dict(Counter(e["event"] for e in all_entries))
