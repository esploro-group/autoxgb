# MCP server

`autoxgb mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io) server
that gives an AI assistant or agent the AutoXGBoost workflow as tools: profile a
dataset, train with walk-forward validation, poll the job, inspect metrics and
folds, predict, explain with SHAP and write a model card.

It is built on the official MCP Python SDK and needs SDK 2.4 or later
(`MCPServer`). Transports: **stdio** (default) and **streamable HTTP**.

## Tools

| Tool | Kind | What it does |
| --- | --- | --- |
| `profile_dataset(path, target?)` | read | Shape, dtypes, missingness, duplicates, quality score, likely time columns and their date ranges, class balance or target distribution, suggested task |
| `list_domain_templates()` | read | Domain templates (e.g. `finance_credit_scoring`, `finance_fraud_detection`) with required and optional features, columns flagged as sensitive, headline metrics and any alert budget. Templates do not set hyperparameters |
| `train_model(path, target, task?, time_column?, n_trials?, n_splits?, gap?, test_size?, metric?, template?, name?, wait_seconds?, split_by?, monotone_constraints?, evaluation_only_columns?, min_group_size?, cv?, label_horizon?, embargo?)` | write | Starts a training job and returns a `job_id`. With `time_column`, tuning defaults to walk-forward and the latest observations form an out-of-time holdout |
| `get_job(job_id)` | read | `queued` / `running` / `cancelling` / `cancelled` / `interrupted` / `completed` / `failed`, Optuna progress (`trial`, `n_trials`, `best_value`), and on completion the model id, holdout metrics, tuning summary and top SHAP features |
| `list_jobs()` | read | Jobs in this workspace, most recent first |
| `cancel_job(job_id)` | write | Request cancellation and return the current job status |
| `list_models()` | read | Models in the workspace with task, target, validation strategy and holdout metrics |
| `get_model(model_id)` | read | Full record: train/holdout periods, fold boundaries, per-fold metrics, best hyperparameters, SHAP importance, input columns |
| `inventory(model_id)` | read | Saved model evidence and fields requiring institution input |
| `predict(model_id, path? \| records?, max_rows?, id_columns?)` | write | Predictions (and class probabilities) for a file or inline records. With `id_columns`, `records` pairs each prediction with those columns of its input row |
| `explain_model(model_id, path?, top_k?, row_index?)` | write | Global mean \|SHAP\| importance; with `row_index`, a single-row breakdown |
| `adverse_action_reasons(model_id, path, max_reasons?, codes?)` | write | Principal adverse-action reasons per row folded back to input columns, optionally mapped through a YAML/CSV reason-code table |
| `compare_models(champion, challenger, path, target, time_column?, benchmark_train?)` | write | [Compare two workspace model IDs](model-risk.md#comparing-two-binary-models) on one labelled holdout, with paired intervals and alert counts |
| `check_stability(model_id, path)` | write | Score and numeric feature [PSI](cli-reference.md#autoxgb-monitor-model-data) for all current rows, with a Markdown report. No target required. |
| `generate_model_card(model_id, intended_use?, limitations?)` | write | Markdown model card saved next to the model |

### Governed experiments

The main `autoxgb mcp` server also exposes governed experiment tools. They use the
same workspace as the other tools and the same `AUTOXGB_ALLOWED_DIRS` dataset
allowlist.

| Tool | Kind | What it does |
| --- | --- | --- |
| `start_experiment(path, target, time_column?, holdout_start?, ...)` | write | Declare the experiment, its data and target, and optionally a sealed out-of-time holdout |
| `list_governed_experiments()` | read | List experiments, ledger status, fit counts and holdout state |
| `check_leakage(experiment_id, drop_columns?, evaluation_only_columns?)` | write | Check features and record leakage findings before fitting |
| `fit(experiment_id, n_trials?, ...)` | write | Validates leakage and queues a fit on development rows; returns a `job_id` |
| `experiment_report(experiment_id)` | read | Report ledger counts, fit results, leakage checks and holdout state |
| `unseal_holdout(experiment_id, model_id, reason)` | write | Evaluate the chosen model on the sealed holdout once |
| `model_card(experiment_id, model_id, intended_use?, limitations?)` | write | Write a model card and inventory record with governance evidence |

Use the tools in this order: declare the experiment with `start_experiment`,
review `check_leakage`, then call `fit`. A successful validation returns a
`job_id` immediately. Poll `get_job(job_id)` for progress and the final result;
use `cancel_job(job_id)` to request cancellation between trials. Select a
candidate using completed development metrics before calling `unseal_holdout`;
`unseal_holdout` returns `GOVERNED_FITS_PENDING` while this experiment has a
queued/running fit or a terminal fit whose ledger finalization is still pending.
Wait for those jobs to finalize and retry; it does not wait for workers. Ordinary
jobs and fits for other experiments do not block unsealing. The standalone
`python -m autoxgb.governance.mcp` server exposes the same job status and
cancellation tools.

Each queued fit snapshots `after_unseal` at the serialized acceptance point,
not when its worker starts or finishes. If unsealing wins the transaction first,
the later accepted fit records `after_unseal: true`; if fit acceptance wins,
unsealing is refused until that job is terminal and finalized. Thus, when unseal
succeeds, all earlier governed fit outcomes are already reflected in the ledger
counts returned by the tool.

Refusals are structured tool results with `ok: false` and an `error` object;
branch on `error.code` rather than parsing messages. Examples include
`DATA_NOT_FOUND` (missing or disallowed dataset), `HOLDOUT_REQUIRED`,
`LEAKAGE_DETECTED`, `FIT_FAILED`, `HOLDOUT_SEALED`,
`FIT_FINALIZATION_FAILED`, `GOVERNED_FITS_PENDING`, `HOLDOUT_ALREADY_UNSEALED`
and `UNKNOWN_EXPERIMENT`.
Validation and leakage refusals occur before a job is accepted. A failed,
cancelled or interrupted job has a structured `FIT_FAILED` result in `get_job`
and exactly one corresponding
`fit_failed` ledger entry; successful jobs expose their fit result there.
Interrupted jobs are not replayed after restart. Their terminal ledger event is
reconciled from the persisted job record when the workspace is reopened.
Transient finalization errors keep the governed result hidden and are retried on
later job reads or after restart. `FIT_FINALIZATION_FAILED` is a persisted error
when the ledger and artifact cannot be reconciled; it is never a successful
public fit result.

With HTTP bearer tokens, `list_governed_experiments`, `experiment_report`,
`get_job`, and `list_jobs` require `read`; fit submission, `cancel_job`, and the
other governed write tools require `train`.

The standalone governed server remains available with
`python -m autoxgb.governance.mcp [--home PATH]`. It retains the
`autoxgb-governed` server name and the same tools and behaviour; choose it when
you want a separate MCP connection containing only governed tools.

`predict`, `explain_model`, `adverse_action_reasons`, `check_stability`, and
`compare_models` carry `readOnlyHint: false` because scoring or explaining a
governed model on rows in its out-of-time holdout appends a ledger entry (and
`check_stability` / `compare_models` also save inventory records). For HTTP
bearer-token auth, `predict`, `explain_model`, and `adverse_action_reasons`
stay in the `read` scope (matching REST `POST /api/models/{id}/predict`).

Resources: `autoxgb://models` (JSON) and `autoxgb://models/{model_id}/card` (Markdown).
Prompt: `walk_forward_study(path, target, time_column)`.

For each name in `likely_time_columns`, `profile_dataset` returns a
`time_column_stats` entry with `min`, `max`, `p75` and `p80` as ISO 8601
timestamps. These summarise all parsed rows; `unparseable_count` includes
missing and invalid values. If nothing parses, all four timestamps are
`null`; if no time column is detected, the mapping is empty. Integer years
(YYYY), compact dates (YYYYMMDD) and 9–10 digit Unix seconds are recognised.
Text dates need an explicit four-digit year. A value with a clock time also
needs a calendar month and day; clock-only and relative values are
counted as unparseable. Mixed time zones are normalised to UTC, treating
naive timestamps as UTC.

The linearly interpolated `p75` and `p80` are candidate `holdout_start`
values for reserving roughly the latest 25% or 20% of rows, respectively.
Ties at the boundary affect the exact share. Before starting a governed
experiment, clean invalid times and convert integer dates to explicit dates.
The holdout parser may also need mixed date formats and offsets to be
normalised first.

For overlapping labels, pass `time_column` and `cv="purged_kfold"` to
`train_model`. Set `label_horizon` and `embargo` in rows or, with
`split_by="period"`, distinct timestamps. Both default to zero.
[Purged k-fold tuning](time-series-validation.md#purged-k-fold-for-overlapping-labels)
can train on rows after each test window. Use the out-of-time holdout to
assess performance on later data.

For binary classification, pass `evaluation_only_columns` (e.g. `["region"]`)
to `train_model` to exclude those columns from training. `generate_model_card`
includes [holdout group metrics](cli-reference.md#holdout-group-metrics)
for groups with at least `min_group_size` rows (default 30). Only the aggregate
card section is saved separately in `model_card.groups.md`. Scoring and
stability checks need no group columns.

For regression or binary classification, `train_model` accepts
`monotone_constraints` as a mapping from numeric input names to `1`
(non-decreasing) or `-1` (non-increasing). The model record and the
Features section of the model card include the requested directions.
See [monotone constraints](cli-reference.md#monotone-constraints).

### Long-running training

Training can take minutes. `train_model` starts a local job and returns a
`job_id`. Poll `get_job` or set `wait_seconds` (up to 300) to wait for a short
run. Each job runs in a separate subprocess. Keep the server alive during
training, including when using stdio. Closing a session that owns the server
stops its workers.

Jobs are stored in `jobs.db` in the MCP workspace. A new session in the same
workspace can look up earlier results by ID. Unfinished jobs whose owner
stopped are marked `interrupted` and are not restarted automatically. Governed
fit terminal ledger entries are reconciled from these persisted terminal job
records; reconciliation is idempotent.
Use `cancel_job` to stop a queued job or ask a worker to stop between trials.
Poll until `cancelling` changes to `cancelled`. If training finished first,
the completed model remains available.

### Workspace and safety

| Variable | Default | Purpose |
| --- | --- | --- |
| `AUTOXGB_HOME` | `~/.autoxgb` | Where models (`models/<id>/model.pkl`), metadata (`meta.json`) and model cards are stored |
| `AUTOXGB_ALLOWED_DIRS` | unset | `os.pathsep`-separated allowlist of directories datasets may be read from |
| `AUTOXGB_MCP_WORKERS` | `1` | Concurrent training jobs |
| `AUTOXGB_API_TOKENS_FILE` | unset | HTTP transports only: TOML file of hashed bearer tokens with scopes; turns authentication on (also `--tokens-file`) |

Models are loaded only by id from the workspace, never from a client-supplied path,
because model files are pickles. Over stdio, anything a library prints is redirected
to stderr so it cannot corrupt the protocol stream. The HTTP transport binds to
`127.0.0.1` and has no authentication unless tokens are configured: with
`--tokens-file tokens.toml` every request needs `Authorization: Bearer <token>`,
read-only tools need the `read` scope and the others `train`. See
[SECURITY.md](../SECURITY.md#optional-token-authentication).

## Install

The MCP server ships with the core package. AutoXGBoost will be published on
PyPI as `autoxgboost` (then `uvx autoxgboost mcp` works). Until then, run it
from GitHub with `uvx`, or from a clone with `uv run`:

```bash
# from GitHub, no clone needed
uvx --from git+https://github.com/esploro-group/autoxgb autoxgb mcp

# from a clone
uv run --directory /path/to/autoxgb autoxgb mcp
```

## Client configuration

### Claude Code

The [plugin](agent-harnesses.md#claude-code) starts this server and the governed one, and
adds skills. To add only this server:

```bash
claude mcp add autoxgb -- uvx --from git+https://github.com/esploro-group/autoxgb autoxgb mcp
# optional: keep models in a project folder
claude mcp add autoxgb -e AUTOXGB_HOME=$PWD/.autoxgb -- uvx --from git+https://github.com/esploro-group/autoxgb autoxgb mcp
```

### Claude Desktop

`~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or
`%APPDATA%\Claude\claude_desktop_config.json` (Windows):

```json
{
  "mcpServers": {
    "autoxgb": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/esploro-group/autoxgb", "autoxgb", "mcp"],
      "env": { "AUTOXGB_HOME": "/Users/you/.autoxgb" }
    }
  }
}
```

### Cursor

`.cursor/mcp.json` in your project (or `~/.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "autoxgb": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/esploro-group/autoxgb", "autoxgb", "mcp"]
    }
  }
}
```

### VS Code (GitHub Copilot agent mode)

`.vscode/mcp.json`:

```json
{
  "servers": {
    "autoxgb": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "git+https://github.com/esploro-group/autoxgb", "autoxgb", "mcp"]
    }
  }
}
```

### Streamable HTTP

```bash
autoxgb mcp --transport streamable-http --port 8765
# endpoint: http://127.0.0.1:8765/mcp
claude mcp add --transport http autoxgb http://127.0.0.1:8765/mcp
```

### Agent frameworks

- **OpenAI Agents SDK**: [`examples/agents/openai_agents_mcp.py`](../examples/agents/openai_agents_mcp.py)
  connects with `MCPServerStdio` (lists tools without an API key; runs an agent if
  `OPENAI_API_KEY` is set).
- **LangChain / LangGraph**: [`examples/agents/langchain_mcp.py`](../examples/agents/langchain_mcp.py)
  loads the tools with `langchain-mcp-adapters` and drives profile, train and model
  card (`uv sync --extra langchain`).

## Registry

[`mcp/server.json`](../mcp/server.json) describes the server for the
[official MCP registry](https://registry.modelcontextprotocol.io) under the name
`io.github.esploro-group/autoxgb`. It validates against the 2025-12-11 schema. It
names the PyPI package `autoxgboost`, which is **not published yet**. See
[`mcp/README.md`](../mcp/README.md) for the submission checklist.
