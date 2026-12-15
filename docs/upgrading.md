# Upgrading Studio and moving data

Studio keeps its SQLite database (`autoxgb.db`), uploaded files (`datasets/`),
fitted models (`models/`) and pipeline files (`pipelines/`) under the directory
passed to `autoxgb serve --data-dir`. The database links datasets, experiments,
models and suggestions. A database file on its own is not a complete backup.

## Back up before upgrading

1. Stop uploads and wait for training and pipeline jobs to finish. Stop Studio
   before upgrading. SQLite's online backup includes committed changes in the
   write-ahead log, but it cannot take a simultaneous snapshot of other files.
2. Keep the previous environment and data directory for rollback. From a
   release that includes the backup command, run the following with a new
   archive name. For an unversioned installation, run the new CLI **before**
   starting the new server, from the original working directory so relative
   paths can be resolved. It upgrades the database copy only.

   ```bash
   autoxgb backup --data-dir ./data --out studio-backup.tar.gz
   ```

3. Install the target release in a separate environment. Restore a trusted
   archive into a directory that does not yet exist.

   ```bash
   autoxgb restore studio-backup.tar.gz --data-dir ./restored
   autoxgb serve --data-dir ./restored
   ```

4. Check a dataset preview, an experiment's model card and predictions from a
   known input before switching over. For rollback, stop the new server and use
   the previous environment with the untouched original directory.

Keep backups private. They include the training data and fitted models. Paths
outside the Studio data directory are left unchanged by migration. Back up
those files separately. Use ordinary files and directories for Studio storage.

## Schema and model versions

Studio runs numbered migrations in order on start-up and refuses a newer
schema than it supports. See **Migrations** in the [changelog](../CHANGELOG.md)
before upgrading. Schema 1 stores the paths of managed datasets and models
relative to the data directory. An unversioned database starts at schema 0.

The database version is independent of the [training manifest](https://github.com/esploro-group/autoxgb/issues/70).
The manifest records the AutoXGBoost and XGBoost versions used to train the
model. Loading warns on major or minor version changes. This does not guarantee
compatibility across releases. Keep the original versions available if you
need to reproduce predictions. The archive includes model `.sha256` and `.sig`
files. Supply the same signing key separately if you used one. See
[model file checks](../SECURITY.md#checking-a-saved-model).

## MCP workspace

The MCP workspace is separate. Stop the MCP server and wait for all jobs to
finish, then copy the entire `AUTOXGB_HOME` directory (default `~/.autoxgb`),
including model metadata and companion files. Set `AUTOXGB_HOME` to the
restored copy before starting the server.
