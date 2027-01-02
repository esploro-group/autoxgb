Cache the workspace `model_id -> experiment` lookup index per ledger `(mtime, size, inode)` in `experiment_for_model` and invalidate entries when a ledger changes (#262).
