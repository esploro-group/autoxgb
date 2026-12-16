# CLI reference

```
autoxgb [--version] COMMAND [ARGS]...
```

| Command | What it does |
| --- | --- |
| `train` | Preprocess, tune with Optuna, fit XGBoost and save the model and a report |
| `validate` | Score a saved model on new labelled data |
| `explain` | SHAP summary, importance and waterfall plots for a saved model |
| `forecast` | Single-series forecasting with automatic lag, rolling and calendar features |
| `serve` | Run the Studio API (FastAPI + SQLite) |
| `mcp` | Run the MCP server (stdio or streamable HTTP) |

Run `autoxgb COMMAND --help` for the authoritative option list. The tables
below match `--help` for version 0.5.0.

## Machine-readable results

Add `--json` to `train`, `validate` or `forecast` to write exactly one JSON
object to stdout. Progress and warnings go to stderr. Without the flag,
the normal terminal output and generated files are unchanged.

| Command | Success fields |
| --- | --- |
| `train` | `task`, `validation` (including the description, holdout label and any period), `metrics` for the holdout, `walk_forward` (fold scores, mean and standard deviation; boundaries are in `validation.folds`), `walk_forward_role` (`tuning` when present), `model_path` and `report_path` |
| `validate` | `task`, `metrics`, `report_path` and `predictions_path` |
| `forecast` | `task`, `horizon`, `frequency`, `steps`, `walk_forward`, `forecast_path` and `summary` (mean, min and max) |

`train` uses the same names for `task`, `validation`, `metrics` and
`walk_forward` as the MCP result. Non-finite metrics are JSON `null`.
The command exits 0 on success or 1 on a handled failure, with an object
such as `{"error":{"code":"input_not_found","message":"Data file not found: input.csv"}}`.
Usage errors on a supported subcommand exit 2 with code `usage_error`
and diagnostics on stderr when `--json` is supplied. Errors before
a supported subcommand is identified still use Typer’s normal output.

## `autoxgb train DATA_PATH TARGET`

| Option | Default | Meaning |
| --- | --- | --- |
| `--task` | `auto` | `classification`, `regression` or `auto`. Auto picks classification for low-cardinality targets |
| `--output`, `-o` | `autoxgb_output` | Where `model.pkl` and `training_report.txt` are written |
| `--test-size` | `0.2` | Holdout fraction. With `--time-column`, this is the most recent fraction of rows |
| `--n-trials` | `100` | Optuna trials |
| `--time-column` | none | Column that orders rows in time. It enables walk-forward tuning and an out-of-time holdout, and it is dropped from the features |
| `--n-splits` | `5` | Walk-forward folds (only with `--time-column`) |
| `--gap` | `0` | Rows embargoed between each train window and the test window that follows it |
| `--metric` | task default | Metric to optimise: `f1_score`, `roc_auc`, `accuracy`, `log_loss` (classification) or `rmse`, `mae`, `r2_score` (regression) |
| `--random-seed` | `42` | Seed for Optuna, the splits and XGBoost |

Example, on the FRED weekly rates frame that `examples/walk_forward_rates.py --csv-out rates_weekly.csv` writes:

```bash
autoxgb train rates_weekly.csv next_week_sign --time-column date \
  --n-splits 5 --gap 1 --metric roc_auc --n-trials 15 --output ./rates_model
```

The command prints a fold table (train rows, test window dates, metrics) and
its mean ± sd, followed by metrics on the out-of-time holdout. See
[time-series-validation.md](time-series-validation.md).

Set `AUTOXGB_PROGRESS_BAR=0` to turn off Optuna's progress bar, for example in CI logs.

### Moving a trained model

`train` writes `model.pkl.sha256` next to `model.pkl`. With
`AUTOXGB_MODEL_SIGNING_KEY` set, it also writes `model.pkl.sig`. Copy the
files together. `validate` and `explain` check the bytes before loading.
Use the same key in both environments. A missing signature then stops the
command unless you pass `--allow-unsigned` for a trusted legacy model.
Without a key, a missing digest produces a warning. A mismatch always stops
the command. See [model file checks](../SECURITY.md#checking-a-saved-model).

## `autoxgb validate DATA_PATH MODEL_PATH TARGET`

Loads `MODEL_PATH` (a `model.pkl` from `train`), scores it on `DATA_PATH`, and
writes `validation_report.txt` and `predictions.csv` to `--output`
(default `validation_output`). Use data the model has not seen. Scoring the
training file reports in-sample numbers.

## `autoxgb explain MODEL_PATH DATA_PATH`

Writes the following to `--output` (default `explanations`):

- `shap_summary.png` and `shap_importance.png`;
- three waterfall plots;
- `feature_importance.csv`;
- `shap_report.txt`.

`--n-samples` (default 100) controls how many rows are explained.

## `autoxgb forecast DATA_PATH TIMESTAMP_COL TARGET`

Uses `TemporalForecaster` with automatic lag, rolling, calendar and holiday
features. Target-derived features on row t use values up to t-1 only, and
multi-step forecasts are recursive: each prediction becomes history for the
next step. Writes `forecast.csv` with `step`, the forecast timestamp, `forecast`
and a 95% quantile interval (`lower_bound`, `upper_bound`). Future timestamps
follow the spacing of the input data. Compare the result with a naive
last-value forecast before trusting it. Options:

- `--horizon` (default 7)
- `--frequency`: `D`, `H`, `W` or `M`
- `--steps`
- `--output-dir` (default `forecasts`)

## `autoxgb backup` and `autoxgb restore`

`autoxgb backup --data-dir ./data --out studio.tar.gz` saves the Studio database
and its data files. Wait for running jobs to finish first. Use a new archive name.
`autoxgb restore studio.tar.gz --data-dir ./restored` restores to a new directory.
See [Upgrading Studio](upgrading.md) for the migration and rollback steps.

## `autoxgb serve`

Starts the Studio API. Options:

- `--port`, `-p` (default 8000)
- `--host` (default `127.0.0.1`; pass `0.0.0.0` to expose it)
- `--data-dir`, `-d` (default `data`): holds the SQLite database, uploaded datasets and models
- `--reload`
- `--cors-origin URL` (repeatable): a browser origin allowed to call the API. Replaces the
  default, `http://localhost:3000` and `http://127.0.0.1:3000` (the Studio dev server).
  Requests from other origins get `403`; a wildcard is refused.

The API has no authentication. See [studio-guide.md](studio-guide.md) and
[SECURITY.md](../SECURITY.md).

## `autoxgb mcp`

Runs the MCP server. Options:

- `--transport`, `-t`: `stdio` (default), `streamable-http` or `sse`
- `--host` (default `127.0.0.1`)
- `--port`, `-p` (default 8765)
- `--home`: the workspace; defaults to `$AUTOXGB_HOME`, or `~/.autoxgb` if that is not set

`autoxgb-mcp` is the same server as a standalone console script. See [mcp.md](mcp.md).

## Environment variables

| Variable | Used by | Meaning |
| --- | --- | --- |
| `AUTOXGB_PROGRESS_BAR` | `train`, Python API | `0` hides the Optuna progress bar |
| `AUTOXGB_HOME` | `mcp` | Workspace for models and model cards (default `~/.autoxgb`) |
| `AUTOXGB_ALLOWED_DIRS` | `mcp` | `os.pathsep`-separated directories the MCP tools may read data from |
| `AUTOXGB_MCP_WORKERS` | `mcp` | Concurrent training jobs (default 1) |
| `AUTOXGB_DATA_DIR` | `serve` | Set from `--data-dir`; the Studio API's storage root |
| `AUTOXGB_CORS_ORIGINS` | `serve` | Comma-separated browser origins allowed to call the Studio API (set by `--cors-origin`) |
| `AUTOXGB_ALLOWED_HOSTS` | `serve` | Comma-separated `Host` names the Studio API accepts; default loopback only when bound to loopback; `*` disables the check |
| `AUTOXGB_CACHE` | `autoxgb.datasets` | Download cache (default `~/.cache/autoxgb`) |
| `OMP_NUM_THREADS` | XGBoost | Cap OpenMP threads on shared machines |
