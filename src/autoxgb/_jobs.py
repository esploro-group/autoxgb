"""Local training jobs. SQLite is the record of truth, never a work queue to replay."""

from collections import deque
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from contextvars import copy_context
from datetime import datetime, timezone
import json
import logging
import multiprocessing as mp
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
import sqlite3
import time
from threading import RLock, Thread
from typing import Any
import uuid

from filelock import FileLock, Timeout


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _db(path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def _terminal(db: sqlite3.Connection, job_id: str, status: str, error: str | None = None) -> None:
    """The caller holds a write transaction. Never replace an already published result."""
    db.execute(
        """UPDATE training_jobs SET status=?, error=?, finished_at=?
           WHERE job_id=? AND status IN ('queued','running','cancelling')""",
        (status, error, _now(), job_id),
    )
    row = db.execute("SELECT experiment_id FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
    if row and row[0] is not None:
        db.execute(
            """UPDATE experiments SET status=?, message=?
               WHERE id=? AND status IN ('queued','running','cancelling')""",
            (status, error or f"Training {status}", row[0]),
        )


def create_job_table(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS training_jobs (
            job_id TEXT PRIMARY KEY, experiment_id INTEGER UNIQUE,
            params TEXT NOT NULL, status TEXT NOT NULL, progress TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, result TEXT, error TEXT
        )""")


class _Stopped(Exception):
    """Leave final cancellation to the parent, after the subprocess exits."""


class Worker:
    """Only this subprocess writes progress and publishes this job's result."""

    def __init__(self, path: Path, job_id: str, events: Connection):
        self.path = path
        self.job_id = job_id
        self.events = events

    @contextmanager
    def writing(self) -> Iterator[sqlite3.Connection]:
        with _db(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT status FROM training_jobs WHERE job_id=?", (self.job_id,)
            ).fetchone()
            parent = mp.parent_process()
            if not row or row[0] != "running" or (parent is not None and not parent.is_alive()):
                raise _Stopped
            yield db

    def progress(self, values: dict[str, Any]) -> None:
        with self.writing() as db:
            db.execute(
                "UPDATE training_jobs SET progress=? WHERE job_id=?",
                (json.dumps(values), self.job_id),
            )
        if values.get("duration_seconds") is not None:
            try:
                self.events.send(values["duration_seconds"])
            except (EOFError, OSError) as exc:
                # The server can exit between the progress commit and this
                # optional metric. Leave recovery to the next owner.
                raise _Stopped from exc

    def finish(
        self, publish: Callable[[sqlite3.Connection], None], result: dict[str, Any] | None = None
    ) -> None:
        # Expensive serialization happens before taking this lock. A cancellation
        # either wins before the rename, or observes a completed job afterwards.
        payload = json.dumps(result) if result is not None else None
        with self.writing() as db:
            publish(db)
            db.execute(
                "UPDATE training_jobs SET status='completed', result=?, finished_at=? WHERE job_id=?",
                (payload, _now(), self.job_id),
            )


def _run(path: Path, job_id: str, train: Callable, events: Connection) -> None:
    with events:
        try:
            with _db(path) as db:
                if not db.execute(
                    """UPDATE training_jobs SET status='running', started_at=?
                       WHERE job_id=? AND status='queued'""",
                    (_now(), job_id),
                ).rowcount:
                    return
            train(Worker(path, job_id, events))
        except _Stopped:
            return
        except Exception as exc:
            with _db(path) as db:
                db.execute("BEGIN IMMEDIATE")
                if (
                    db.execute(
                        "SELECT status FROM training_jobs WHERE job_id=?", (job_id,)
                    ).fetchone()[0]
                    == "running"
                ):
                    _terminal(db, job_id, "failed", f"{type(exc).__name__}: {exc}")


class JobRunner:
    """Bounded workers for one local frontend. Persist data, never callables."""

    def __init__(
        self, path: Path, logger: logging.Logger, max_workers: int = 1, metrics: Any = None
    ):
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.path = path
        self.logger = logger
        self.metrics = metrics
        self.limit = max_workers
        self._mutex = RLock()
        self._queued: deque[tuple[str, Callable, Any]] = deque()
        self._processes: dict[str, BaseProcess] = {}
        self._watchers: dict[str, Thread] = {}
        self._locks: dict[str, FileLock] = {}
        self._terminal_callbacks: list[tuple[Callable[[dict[str, Any]], None], bool]] = []
        self._closed = False
        with _db(path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            create_job_table(db)
            self._prune_terminal_locks(db)
        self.recover()

    def add_terminal_callback(
        self,
        callback: Callable[[dict[str, Any]], None],
        *,
        skip_finalized_governed: bool = False,
    ) -> None:
        """Register a terminal reconciler; optionally skip persisted governed finalizations."""
        self._terminal_callbacks.append((callback, skip_finalized_governed))
        self._reconcile_terminal_jobs()

    def _notify_terminal(self, job_id: str) -> bool:
        if not self._terminal_callbacks:
            return True
        with _db(self.path) as db:
            row = db.execute("SELECT * FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None or row["status"] not in (
            "completed",
            "failed",
            "cancelled",
            "interrupted",
        ):
            return False
        item = dict(row)
        for field in ("params", "progress", "result"):
            if item[field] is not None:
                item[field] = json.loads(item[field])
        governed_finalized = (
            isinstance(item["params"], dict)
            and "_governed_fit" in item["params"]
            and isinstance(item["result"], dict)
            and item["result"].get("_governed_finalized") is True
        )
        succeeded = True
        for callback, skip_finalized_governed in self._terminal_callbacks:
            if skip_finalized_governed and governed_finalized:
                continue
            try:
                callback(item)
            except Exception:
                succeeded = False
                self.logger.exception("Terminal callback failed", extra={"job_id": job_id})
        return succeeded

    def _reconcile_terminal_jobs(self) -> set[str]:
        if not self._terminal_callbacks:
            return set()
        with _db(self.path) as db:
            rows = db.execute("""SELECT job_id FROM training_jobs
                   WHERE status IN ('completed','failed','cancelled','interrupted')""").fetchall()
        job_ids = {row[0] for row in rows}
        for row in rows:
            self._notify_terminal(row[0])
        return job_ids

    def _prune_terminal_locks(self, db: sqlite3.Connection) -> None:
        # Check leftovers once at startup, not on every job-status poll.
        prefix = self.path.name + "."
        for path in self.path.parent.glob("*.lock"):
            if not path.name.startswith(prefix) or path.is_symlink() or not path.is_file():
                continue
            key = path.name[len(prefix) : -len(".lock")]
            if not db.execute(
                """SELECT 1 FROM training_jobs WHERE job_id=?
                   AND status IN ('completed','failed','cancelled','interrupted')""",
                (key,),
            ).fetchone():
                continue
            # The worker may have committed its result before its watcher exits.
            lock = self._lock(key)
            try:
                lock.acquire(timeout=0)
            except (Timeout, OSError):
                continue
            lock.release()
            self._remove_lock_file(lock)

    @staticmethod
    def _remove_lock_file(lock: FileLock) -> None:
        # Job IDs are never replayed. Only discard a terminal job's file, after
        # releasing the OS lock. A failed unlink can be retried on next startup.
        with suppress(OSError):
            Path(lock.lock_file).unlink(missing_ok=True)

    def recover(self) -> None:
        """A different server may have stopped since this one started."""
        with _db(self.path) as db:
            active = db.execute(
                "SELECT job_id FROM training_jobs WHERE status IN ('queued','running','cancelling')"
            ).fetchall()
        for row in active:
            if row[0] in self._locks:
                continue
            # A second client can open the same workspace while the first is
            # alive. An OS lock goes away on process death, unlike a saved PID.
            status = "active"
            try:
                lock = self._lock(row[0])
                with lock.acquire(timeout=0):
                    status = self._reap(row[0])
            except Timeout:
                continue
            self._remove_lock_file(lock)
            if status != "deleted":
                self._notify_terminal(row[0])

    def _lock(self, job_id: str) -> FileLock:
        return FileLock(f"{self.path}.{job_id}.lock", thread_local=False)

    def _reap(self, job_id: str) -> str:
        with _db(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT status FROM training_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if row is None:
                # A completed experiment can be deleted before the watcher exits.
                return "deleted"
            status = row[0]
            if status in ("queued", "running", "cancelling"):
                status = "cancelled" if status == "cancelling" else "interrupted"
                _terminal(db, job_id, status)
            return status

    def submit(
        self,
        train: Callable,
        params: dict[str, Any],
        *,
        create_experiment: Callable[[sqlite3.Connection], int] | None = None,
        prepare_job: Callable[[sqlite3.Connection, str], None] | None = None,
        job_id: str | None = None,
    ) -> str:
        with self._mutex:
            if self._closed:
                raise RuntimeError("Job runner is closed")
            key = job_id or uuid.uuid4().hex
            lock = self._lock(key)
            lock.acquire(timeout=0)
            try:
                with _db(self.path) as db:
                    experiment_id = create_experiment(db) if create_experiment else None
                    if prepare_job is not None:
                        if not db.in_transaction:
                            db.execute("BEGIN IMMEDIATE")
                        prepare_job(db, key)
                    db.execute(
                        """INSERT INTO training_jobs(job_id,experiment_id,params,status,created_at)
                           VALUES (?,?,?,'queued',?)""",
                        (key, experiment_id, json.dumps(params), _now()),
                    )
            except BaseException:
                lock.release()
                raise
            self._locks[key] = lock
            self._queued.append((key, train, copy_context()))
            self._dispatch()
            return key

    def _release(self, key: str, *, terminal: bool = True) -> None:
        lock = self._locks.pop(key)
        lock.release()
        if terminal:
            self._remove_lock_file(lock)

    def _signal(self, job_id: str, status: str) -> None:
        with _db(self.path) as db:
            row = db.execute(
                "SELECT experiment_id FROM training_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
        if not row:
            return
        self.logger.info("Training %s", status, extra={"job_id": row[0] or job_id})
        if self.metrics is not None:
            self.metrics.jobs.labels(status).inc()

    def _dispatch(self) -> None:
        ctx = mp.get_context("spawn")
        while self._queued and len(self._processes) < self.limit and not self._closed:
            key, train, context = self._queued.popleft()
            reader, writer = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_run, args=(self.path, key, train, writer), daemon=True)
            try:
                proc.start()
            except Exception as exc:
                reader.close()
                with _db(self.path) as db:
                    _terminal(db, key, "failed", str(exc))
                try:
                    self._notify_terminal(key)
                    context.run(self._signal, key, "failed")
                finally:
                    self._release(key)
                continue
            finally:
                writer.close()
            self._processes[key] = proc
            context.run(self._signal, key, "running")
            watcher = Thread(target=context.run, args=(self._watch, key, reader, proc), daemon=True)
            self._watchers[key] = watcher
            watcher.start()

    def _watch(self, key: str, reader: Connection, proc: BaseProcess) -> None:
        with reader:
            try:
                # A worker killed during spawn may never have received its
                # pipe handle. In that case EOF alone cannot wake the reader.
                while reader in wait([reader, proc.sentinel]):
                    seconds = reader.recv()
                    if self.metrics is not None:
                        self.metrics.trials.observe(seconds)
            except (EOFError, OSError):
                pass
        proc.join()
        with self._mutex:
            status = None
            try:
                status = self._reap(key)
                if status != "deleted":
                    self._notify_terminal(key)
                    self._signal(key, status)
            finally:
                del self._processes[key]
                del self._watchers[key]
                self._release(key, terminal=status is not None)
                self._dispatch()

    def cancel(self, key: str) -> str:
        with self._mutex:
            with _db(self.path) as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT status,experiment_id FROM training_jobs WHERE job_id=?", (key,)
                ).fetchone()
                if not row:
                    raise KeyError(key)
                if row[0] not in ("running", "queued"):
                    return row[0]
                db.execute("UPDATE training_jobs SET status='cancelling' WHERE job_id=?", (key,))
                if row[1] is not None:
                    db.execute(
                        "UPDATE experiments SET status='cancelling',message='Cancelling' WHERE id=?",
                        (row[1],),
                    )
            if key in self._locks and key not in self._processes:
                self._queued = deque(item for item in self._queued if item[0] != key)
                status = self._reap(key)
                try:
                    self._notify_terminal(key)
                finally:
                    self._release(key)
                return status
            return "cancelling"

    def records(self, key: str | None = None) -> list[dict[str, Any]]:
        self.recover()
        reconciled = self._reconcile_terminal_jobs() if key is None else set()
        with _db(self.path) as db:
            rows = db.execute(
                """SELECT * FROM training_jobs WHERE experiment_id IS NULL
                   AND (? IS NULL OR job_id=?) ORDER BY created_at DESC""",
                (key, key),
            ).fetchall()
        terminal = [
            row["job_id"]
            for row in rows
            if row["status"]
            in (
                "completed",
                "failed",
                "cancelled",
                "interrupted",
            )
            and row["job_id"] not in reconciled
        ]
        for job_id in terminal:
            self._notify_terminal(job_id)
        if terminal:
            with _db(self.path) as db:
                rows = db.execute(
                    """SELECT * FROM training_jobs WHERE experiment_id IS NULL
                       AND (? IS NULL OR job_id=?) ORDER BY created_at DESC""",
                    (key, key),
                ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            del item["experiment_id"]
            for field in ("params", "progress", "result"):
                if item[field] is not None:
                    item[field] = json.loads(item[field])
            if "_governed_fit" in item["params"] and not (
                item["result"] and item["result"].get("_governed_finalized")
            ):
                item["result"] = None
            result.append(item)
        return result

    def close(self) -> None:
        with self._mutex:
            self._closed = True
            while self._queued:
                key, _, _ = self._queued.popleft()
                try:
                    self._reap(key)
                    self._notify_terminal(key)
                finally:
                    self._release(key)
            watchers = list(self._watchers.values())
            for proc in self._processes.values():
                if proc.is_alive():
                    proc.terminate()
        # Do not join while holding the mutex the reapers need.
        deadline = time.monotonic() + 3
        for watcher in watchers:
            watcher.join(max(0, deadline - time.monotonic()))
