"""Schema upgrades and portable snapshots for the Studio data directory."""

import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

DATABASE = "autoxgb.db"
FOLDERS = ("datasets", "models", "pipelines")


def read_dataset(path: Path) -> pd.DataFrame:
    """Read a stored dataset; uploads are saved with a ``.csv`` or ``.parquet`` suffix."""
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


def _v1(conn: sqlite3.Connection, data_dir: Path) -> None:
    """Create the original tables and make Studio-managed paths relocatable."""
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            rows INTEGER,
            columns INTEGER,
            file_size INTEGER,
            column_names TEXT,
            column_types TEXT,
            description TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            dataset_id INTEGER,
            target_column TEXT,
            task TEXT,
            status TEXT DEFAULT 'pending',
            progress INTEGER DEFAULT 0,
            message TEXT,
            config TEXT,
            metrics TEXT,
            model_path TEXT,
            feature_importance TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP,
            FOREIGN KEY (dataset_id) REFERENCES datasets(id)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            experiment_id INTEGER,
            filepath TEXT NOT NULL,
            task TEXT,
            metrics TEXT,
            is_active INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (experiment_id) REFERENCES experiments(id)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS suggestions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER,
            category TEXT,
            priority TEXT,
            title TEXT,
            description TEXT,
            action TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (dataset_id) REFERENCES datasets(id)
        )
    """)

    root = data_dir.resolve()
    for table, column in (
        ("datasets", "filepath"),
        ("experiments", "model_path"),
        ("models", "filepath"),
    ):
        rows = conn.execute(f"SELECT id, {column} FROM {table} WHERE {column} IS NOT NULL")
        for row_id, value in rows.fetchall():
            # v0 stored absolute paths or paths relative to the launch directory.
            path = Path(value).resolve()
            if path.is_relative_to(root):
                conn.execute(
                    f"UPDATE {table} SET {column} = ? WHERE id = ?",
                    (path.relative_to(root).as_posix(), row_id),
                )


def _v2(conn: sqlite3.Connection, data_dir: Path) -> None:
    """Record new jobs and retire in-process runs left behind by older Studio."""
    from autoxgb._jobs import create_job_table

    create_job_table(conn)
    conn.execute("""UPDATE experiments SET status='interrupted', message='Training interrupted'
           WHERE status='running' AND NOT EXISTS
           (SELECT 1 FROM training_jobs WHERE experiment_id=experiments.id)""")


# Append migrations in order. Entry n moves schema n to n + 1.
MIGRATIONS = (_v1, _v2)


def migrate(conn: sqlite3.Connection, data_dir: Path) -> None:
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version < 0:
            raise ValueError(f"Invalid Studio schema version: {version}")
        if version > len(MIGRATIONS):
            raise ValueError(
                f"Studio schema {version} is newer than supported ({len(MIGRATIONS)}). "
                "Upgrade AutoXGBoost before opening this directory."
            )
        for index in range(version, len(MIGRATIONS)):
            MIGRATIONS[index](conn, data_dir)
            conn.execute(f"PRAGMA user_version = {index + 1}")


def backup_studio(data_dir: Path, out: Path) -> None:
    """Snapshot committed SQLite rows, including WAL data, without editing the source."""
    database = data_dir / DATABASE
    if not database.is_file():
        raise ValueError(f"No Studio database at {database}")
    if out.exists():
        raise ValueError(f"{out} already exists; choose a new archive name")
    if any(out.resolve().is_relative_to((data_dir / folder).resolve()) for folder in FOLDERS):
        raise ValueError("Write the backup outside the directories being archived")
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / DATABASE
        with (
            closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(snapshot)) as dst,
        ):
            src.backup(dst)
            # A v0 snapshot still knows its original root only at backup time.
            migrate(dst, data_dir)
        target = out.open("xb")
        try:
            with target, tarfile.open(fileobj=target, mode="w:gz") as archive:
                archive.add(snapshot, arcname=DATABASE)
                for folder in FOLDERS:
                    if (data_dir / folder).is_dir():
                        archive.add(data_dir / folder, arcname=folder)
        except Exception:
            out.unlink(missing_ok=True)
            raise


def restore_studio(archive: Path, data_dir: Path) -> None:
    """Publish a complete restore in a new directory, leaving existing data alone."""
    if data_dir.exists():
        raise ValueError(f"Restore requires a new directory: {data_dir}")
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir.parent) as tmp:
        stage = Path(tmp) / "studio"
        with tarfile.open(archive, "r:gz") as source:
            for member in source:
                if not (member.isfile() or member.isdir()):
                    raise ValueError("Expected only files and directories in a Studio backup")
                if member.name != DATABASE and member.name.split("/")[0] not in FOLDERS:
                    raise ValueError(f"Unexpected Studio backup entry: {member.name}")
                source.extract(member, stage, filter="data")
        db = stage / DATABASE
        if not db.is_file():
            raise ValueError("Backup has no Studio database")
        with closing(sqlite3.connect(db)) as conn:
            tables = {
                row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not {"datasets", "experiments", "models", "suggestions"} <= tables:
                raise ValueError("Incomplete Studio database")
            if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("Studio database check failed")
            migrate(conn, stage)
        stage.rename(data_dir)
