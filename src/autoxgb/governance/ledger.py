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
from filelock import FileLock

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

    def _file_lock(self) -> FileLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return FileLock(f"{self.path}.lock", thread_local=False)

    def append(self, *args: Any, **fields: Any) -> dict[str, Any]:
        """Write one entry and return it, with ``seq`` and the hash chain filled in."""
        event, fields = self._event_and_fields(args, fields)
        with self._lock, self._file_lock():
            return self._append_locked(event, fields, self._read_entries())

    def append_terminal_once(self, event: str, *, job_id: str, **fields: Any) -> dict[str, Any]:
        """Append one fit terminal event for a job, serialized across processes."""
        if event not in {"fit", "fit_failed"}:
            raise ValueError(f"Unsupported terminal fit event: {event!r}")
        if not job_id:
            raise ValueError("job_id must not be empty")
        if "job_id" in fields and fields["job_id"] != job_id:
            raise ValueError("job_id must match the idempotency key")
        fields["job_id"] = job_id
        self._validate_fields(fields)
        with self._lock, self._file_lock():
            entries = self._read_entries()
            existing = [
                entry
                for entry in entries
                if entry.get("event") in {"fit", "fit_failed"} and entry.get("job_id") == job_id
            ]
            if len(existing) > 1:
                raise ValueError(f"Multiple terminal fit entries already exist for job {job_id}")
            if existing:
                if existing[0].get("event") != event:
                    raise ValueError(
                        f"Job {job_id} already has terminal event {existing[0].get('event')!r}"
                    )
                return existing[0]
            return self._append_locked(event, fields, entries)

    @staticmethod
    def _event_and_fields(
        args: tuple[Any, ...], fields: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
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
        return event, fields

    @classmethod
    def _validate_fields(cls, fields: dict[str, Any]) -> None:
        reserved = sorted(cls._RESERVED_FIELDS.intersection(fields))
        if reserved:
            raise ValueError(
                f"ExperimentLedger.append cannot accept reserved field(s): {', '.join(reserved)}"
            )

    def _append_locked(
        self, event: str, fields: dict[str, Any], entries: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self._validate_fields(fields)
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
        with self._lock, self._file_lock():
            out = self._read_entries()
        if event is not None:
            out = [e for e in out if e.get("event") == event]
        return out

    def _read_entries(self) -> list[dict[str, Any]]:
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
        return out

    def verify(self, entries: list[dict[str, Any]] | None = None) -> list[str]:
        """Return a list of problems with the hash chain; empty means intact."""
        problems = []
        prev = None
        if entries is None:
            indexed_entries: list[tuple[int, dict[str, Any]]] = []
            with self._lock, self._file_lock():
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
