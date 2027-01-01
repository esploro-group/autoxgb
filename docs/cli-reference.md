# CLI reference

```
autoxgb [--version] COMMAND [ARGS]...
```

| Command | What it does |
| --- | --- |
| `train` | Preprocess, tune with Optuna, fit XGBoost and save the model and a report |
| `inventory` | Export saved model evidence and identify fields the institution must supply |
| `compare` | Compare two binary classifiers on the same labelled holdout |
| `monitor` | Compare scores and numeric features with their training distributions |
| `validate` | Score a saved model on new labelled data |
| `explain` | SHAP summary, importance and waterfall plots for a saved model |
| `forecast` | Single-series forecasting with automatic lag, rolling and calendar features |
| `predict` | Score new rows with a saved model, without needing the target column |
| `experiment` | [Governed experiments](#autoxgb-experiment): leakage checks, counted fits and a sealed holdout |
| `serve` | Run the Studio API (FastAPI + SQLite) |
| `mcp` | Run the MCP server (stdio or streamable HTTP) |

Run `autoxgb COMMAND --help` for the authoritative option list. The tables
below match `--help` for version 0.5.0.

## Machine-readable results

Add `--json` to `inventory`, `compare`, `monitor`, `train`, `validate`, `predict` or `forecast`
to write exactly one JSON object to stdout. Progress and warnings go to stderr.
Without the flag, the normal terminal output and generated files are unchanged.

| Command | Success fields |
| --- | --- |
| `inventory` | [Model inventory](schemas/inventory.schema.json), including `missing`, `requires_institution_input` and `unavailable` |
| `train` | `task`, `validation` (including the description, holdout label and any period), `metrics` for the holdout, `walk_forward` (fold scores, mean and standard deviation; boundaries are in `validation.folds`), `walk_forward_role` (`tuning` when present), `model_path` and `report_path` |
| `compare` | Row and class counts, `models`, `difference`, `common_counts`, training-window check and Markdown |
| `monitor` | `development_rows`, `current_rows`, `scores`, `features`, `thresholds`, `source` and `markdown` |
| `validate` | `task`, `metrics`, `report_path` and `predictions_path` |
| `forecast` | `task`, `horizon`, `frequency`, `steps`, `walk_forward`, `forecast_path` and `summary` (mean, min and max) |

`train` uses the same names for `task`, `validation`, `metrics` and
`walk_forward` as the MCP result. Non-finite metrics are JSON `null`.
The command exits 0 on success or 1 on a handled failure, with an object
such as `{"error":{"code":"input_not_found","message":"Data file not found: input.csv"}}`.
Usage errors on a supported subcommand exit 2 with code `usage_error`
and diagnostics on stderr when `--json` is supplied. Errors before
a supported subcommand is identified still use Typer’s normal output.
[`autoxgb experiment`](#autoxgb-experiment) has its own error object and exit codes.

## `autoxgb train DATA_PATH TARGET`

| Option | Default | Meaning |
| --- | --- | --- |
| `--task` | `auto` | `classification`, `regression` or `auto`. Auto picks classification for low-cardinality targets |
| `--output`, `-o` | `autoxgb_output` | Where `model.pkl` and `training_report.txt` are written |
| `--test-size` | `0.2` | Holdout fraction. With `--time-column`, this is the most recent fraction of rows |
| `--n-trials` | `100` | Optuna trials |
| `--pruning` | off | Prune weak trials across folds (requires `--time-column`) |
| `--n-jobs` | none | XGBoost threads per model |
| `--device` | none | XGBoost device: `cpu` or `cuda` |
| `--optuna-jobs` | `1` | Number of concurrent Optuna trials |
| `--early-stopping-rounds` | none | Patience for early stopping within walk-forward folds |
| `--time-column` | none | Column that orders rows in time. It enables walk-forward tuning and an out-of-time holdout, and it is dropped from the features |
| `--n-splits` | `5` | Walk-forward folds (only with `--time-column`) |
| `--cv` | `walk_forward` | Time-based tuning: `walk_forward` or `purged_kfold` |
| `--label-horizon` | `0` | Purged k-fold label horizon in rows or observed periods |
| `--embargo` | `0` | Additional units omitted after each test label window |
| `--gap` | `0` | Rows, periods or a duration such as `1D` before walk-forward tests and the holdout |
| `--entity-column` | none | With `--time-column`, exclude test IDs from each training window |
| `--split-by` | `row` | Use `row` or `period` to count `--test-size` and integer `--gap` by row or distinct timestamp |
| `--metric` | task default | Metric to optimise: `f1_score`, `roc_auc`, `accuracy`, `precision`, `recall`, `log_loss` (classification) or `rmse`, `mae`, `mse`, `r2_score`, `r2`, `mape` (regression) |
| `--evaluation-only` | none | Holdout grouping column to exclude from training. Repeat for each column |
| `--min-group-size` | 30 | Minimum holdout rows per group for reporting and comparison (at least 2) |
| `--monotone` | none | Repeat `FEATURE:+1` or `FEATURE:-1` to constrain numeric features by name |
| `--random-seed` | `42` | Seed for Optuna, the splits and XGBoost |
| `--mlflow-experiment` | none | Log the run to MLflow under this experiment name |
| `--mlflow-tracking-uri` | none | MLflow tracking URI |
| `--json` | off | Emit one JSON result to stdout |

Example, on the FRED weekly rates frame that `examples/walk_forward_rates.py --csv-out rates_weekly.csv` writes:

```bash
autoxgb train rates_weekly.csv next_week_sign --time-column date \
  --n-splits 5 --gap 1 --metric roc_auc --n-trials 15 --output ./rates_model
```

The command prints a fold table (train rows, test window dates, metrics) and
its mean ± sd, followed by metrics on the out-of-time holdout. See
[time-series-validation.md](time-series-validation.md).

Set `AUTOXGB_PROGRESS_BAR=0` to turn off Optuna's progress bar, for example in CI logs.

### Holdout group metrics

For binary classification, `--evaluation-only region --min-group-size 30`
keeps `region` out of feature engineering, encoding and fitting. The training
report (`training_report.txt`) compares groups on the same holdout used for
evaluation. Prediction needs no group columns. In Python, use
`Workspace.train(..., evaluation_only_columns=["region"])` and then
`Workspace.model_card(model_id)`. For a trainer, pass the group frame separately
as `fit(X, y, evaluation_only=groups)` with the same index and row order as `X`.

The positive class is the second encoded class. When training chose an alert
threshold, the report counts scores at or above that threshold on the same
raw or calibrated scale. Otherwise it counts probabilities above 0.5.
For each column, it omits missing labels and groups below the minimum
**before** any comparison.

- [Selection rate](https://fairlearn.org/main/api_reference/generated/fairlearn.metrics.selection_rate.html)
  is the fraction predicted positive. Its
  [ratio](https://fairlearn.org/main/api_reference/generated/fairlearn.metrics.demographic_parity_ratio.html)
  divides the lowest group rate by the highest.
- [True positive rate](https://fairlearn.org/main/api_reference/generated/fairlearn.metrics.true_positive_rate.html)
  and [false positive rate](https://fairlearn.org/main/api_reference/generated/fairlearn.metrics.false_positive_rate.html)
  measure that fraction among actual positives and actual negatives respectively.
  Each gap is the highest defined group rate minus the lowest.
- `N/A` indicates a zero denominator or fewer than two defined rates to compare.

The minimum is a reporting choice. Excluding a column does not rule out proxies,
and these differences cannot establish their cause. Review the report before
sharing it. It contains group names and aggregate results. The saved model and
manifest contain no group assignments.

### Monotone constraints

For example, `--monotone dti:+1 --monotone income:-1` makes the regression
prediction or positive-class probability non-decreasing in `dti` and
non-increasing in `income`, holding the other model inputs fixed. Flat
segments are allowed. No directions are imposed by default.

In Python, pass `monotone_constraints={"dti": 1, "income": -1}` to
`AutoXGBTrainer`, a scikit-learn estimator or `Workspace.train`.
Use numeric input names, never column positions or generated one-hot names.
Each name must remain a single numeric feature in every training window.
A fitted sigmoid that would reverse the directions is rejected.

### Moving a trained model

`train` writes `model.pkl.sha256` next to `model.pkl`. With
`AUTOXGB_MODEL_SIGNING_KEY` set, it also writes `model.pkl.sig`. Copy the
files together. `validate` and `explain` check the bytes before loading.
Use the same key in both environments. A missing signature then stops the
command unless you pass `--allow-unsigned` for a trusted legacy model.
Without a key, a missing digest produces a warning. A mismatch always stops
the command. See [model file checks](../SECURITY.md#checking-a-saved-model).

## `autoxgb inventory MODEL_ID`

```sh
autoxgb inventory "$MODEL_ID" --json > inventory.json
```

Use the ID from `Workspace.train` or MCP `list_models` in the same workspace
(`AUTOXGB_HOME`, default `~/.autoxgb`). The command reads metadata and aggregate
reports only. Standalone `.pkl` files have no workspace ID. Without `--json`
the command prints the same record with indentation. An unknown ID exits 1
with error code `inventory_failed` in JSON mode.

`Workspace.inventory(model_id)` and the MCP tool `inventory` return the same
[record](model-risk.md#model-inventory). Workspace monitoring saves the latest
PSI report. Comparing workspace IDs saves the latest results per challenger
under the champion. These operations need write access to the model directory.
Standalone file commands do not update the workspace.

## `autoxgb compare CHAMPION CHALLENGER DATA`

Supply two model IDs from `AUTOXGB_HOME` or two trusted `.pkl` files from
`autoxgb train`. Use workspace IDs for models trained with a domain template.
`DATA` is a labelled CSV or Parquet file. The default output is a
[Markdown comparison](model-risk.md#comparing-two-binary-models).

```sh
autoxgb compare old/model.pkl new/model.pkl holdout.csv --target outcome --time-column day
```

| Option | Meaning |
| --- | --- |
| `--target` | Required outcome column |
| `--time-column` | Check the time column against both fitted models |
| `--benchmark-train` | Earlier labelled CSV or Parquet data for a logistic benchmark |
| `--allow-unsigned` | Allow trusted legacy `.pkl` files without a signature |
| `--json` | Write a single JSON object instead of Markdown |

## `autoxgb monitor MODEL DATA`

```sh
autoxgb monitor ./output/model.pkl current.csv > stability.md
autoxgb monitor ./output/model.pkl current.csv --json | jq .features
```

By default, `monitor` prints the Markdown report. With `--json`, `scores` and `features`
contain unrounded Population Stability Index (PSI) values. The `markdown` field holds
the same report as the default output.

Give the saved tabular model and a CSV or Parquet file with the input columns.
No target is needed. For a workspace model, use `Workspace.monitor(model_id, path)`
or the MCP tool `check_stability` to apply the same template as during training.
Both return the Markdown report and unrounded PSI values.
Older models without a saved reference need retraining for monitoring.
With `AUTOXGB_MODEL_SIGNING_KEY` set, pass `--allow-unsigned` to monitor a trusted
legacy model that has no signature.

Each numeric input and score uses its own deciles from the final training rows,
excluding the holdout. Repeated cuts collapse and the outer bins extend beyond
the training range. With fewer than ten distinct values, each gets a bin and
new values share an unseen bin. Missing values always have a separate bin.
The score is the positive-class probability for binary models (calibrated if
enabled), each class probability for multiclass models, or the regression prediction.

PSI sums `(current - reference) * ln(current / reference)` over bin shares,
replacing zero shares with 0.0001. The 0.10 and 0.25 reference points are
[conventions](https://doi.org/10.21314/JRMV.2020.227), with no automatic
pass or fail. A distribution shift does not measure predictive performance.
That requires observed outcomes.

## `autoxgb validate DATA_PATH MODEL_PATH TARGET`

Loads `MODEL_PATH` (a `model.pkl` from `train`), scores it on `DATA_PATH`, and
writes `validation_report.txt` and `predictions.csv` to `--output`
(default `validation_output`). Use data the model has not seen. Scoring the
training file reports in-sample numbers.

## `autoxgb predict MODEL_PATH DATA_PATH`

Scores new rows without needing the target column, and writes one row per input
row to `--output` / `-o` (default `predictions.csv`; `.csv` or `.parquet`):

- the columns named in `--id-cols` (comma-separated), so results can be joined back;
- `prediction`;
- `probability_<class>` for each class of a classification model;
- `model_sha256`, the hash of the model file that made the prediction.

```bash
autoxgb predict model.pkl today.parquet --id-cols timestamp,symbol -o preds.parquet
```

Ids that change when a CSV is parsed, such as `00123` or `NA`, are kept as text.
`--json` prints the number of rows, the model hash and the output path.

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

## `autoxgb experiment`

Runs a [governed experiment](ai-native.md) from a shell. The commands do what the
[governed MCP tools](ai-native.md#mcp) do, in the same workspace (`$AUTOXGB_HOME`).

| Command | What it does |
| --- | --- |
| `start DATA_PATH TARGET` | Declare the experiment. With `--time-column`, `--holdout-start` is required and seals the rows on or after that date. Also `--holdout-end`, `--id-column`, `--entity-column`, `--entity-disjoint`, `--availability COLUMN=DURATION` and `--name` |
| `check-leakage EXPERIMENT_ID` | Findings on the development rows. `--drop`, `--evaluation-only` |
| `fit EXPERIMENT_ID` | Leakage check, then a fit. `--n-trials` (default 5), `--drop`, `--acknowledge COLUMN=REASON`, `--n-splits`, `--gap`, `--metric`, `--evaluation-only`, `--min-group-size` |
| `report EXPERIMENT_ID` | Every fit, the counts and the state of the holdout |
| `unseal EXPERIMENT_ID MODEL_ID --reason TEXT` | Unseal the holdout, once, and score the chosen model on it |
| `card EXPERIMENT_ID MODEL_ID` | Write the model card and inventory record. `--intended-use`, `--limitation` |
| `list` | Experiments, newest first |

Repeat `--id-column`, `--drop`, `--evaluation-only`, `--acknowledge`, `--availability`,
`--intended-use` and `--limitation` for several values.

```bash
autoxgb experiment start loans.csv default --time-column application_date \
  --holdout-start 2024-01-01 --id-column loan_id --json
autoxgb experiment check-leakage EXPERIMENT_ID --json
autoxgb experiment fit EXPERIMENT_ID --drop chargeoff_amount --n-trials 10 --json
autoxgb experiment unseal EXPERIMENT_ID MODEL_ID --reason "best walk-forward AUC" --json
autoxgb experiment card EXPERIMENT_ID MODEL_ID --json
```

With `--json`, each command writes one JSON object to stdout, the same one as the MCP
tool, and everything else goes to stderr. A refusal looks like
`{"ok":false,"error":{"code":"...","message":"...","details":{},"next_actions":[]}}`.
The exit code is 0 only when `ok` is true:

| Exit code | Meaning | `error.code` |
| --- | --- | --- |
| 0 | Success | |
| 1 | Any other refusal or failure | such as `UNKNOWN_EXPERIMENT` or `COLUMN_NOT_FOUND` |
| 2 | Usage error | `usage_error` |
| 3 | Leakage would block a fit | `LEAKAGE_DETECTED`. `check-leakage` prints its report instead of an error |
| 4 | The holdout is sealed, or already spent | `HOLDOUT_SEALED`, `HOLDOUT_ALREADY_UNSEALED` |
| 5 | Training failed; the attempt is counted | `FIT_FAILED` |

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
