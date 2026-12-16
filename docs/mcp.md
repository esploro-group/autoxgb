# MCP server

`autoxgb mcp` runs a [Model Context Protocol](https://modelcontextprotocol.io) server
that gives an AI assistant or agent the AutoXGBoost workflow as tools: profile a
dataset, train with walk-forward validation, poll the job, inspect metrics and
folds, predict, explain with SHAP and write a model card.

It is built on the official MCP Python SDK and works with SDK 1.x (`FastMCP`) and
2.x (`MCPServer`). Transports: **stdio** (default) and **streamable HTTP**.

## Tools

| Tool | Kind | What it does |
| --- | --- | --- |
| `profile_dataset(path, target?)` | read | Shape, dtypes, missingness, duplicates, quality score, likely time columns, class balance or target distribution, suggested task |
| `list_domain_templates()` | read | Domain templates (e.g. `finance_credit_scoring`, `finance_fraud_detection`) with required and optional features |
| `train_model(path, target, task?, time_column?, n_trials?, n_splits?, gap?, test_size?, metric?, template?, name?, wait_seconds?, monotone_constraints?, evaluation_only_columns?, min_group_size?)` | write | Starts a training job and returns a `job_id`. With `time_column`: expanding-window walk-forward tuning, `gap` rows embargoed between train and test, and an out-of-time holdout |
| `get_job(job_id)` | read | `queued` / `running` / `completed` / `failed`, Optuna progress (`trial`, `n_trials`, `best_value`), and on completion the model id, holdout metrics, walk-forward summary and top SHAP features |
| `list_jobs()` | read | Jobs started by this server process |
| `list_models()` | read | Models in the workspace with task, target, validation strategy and holdout metrics |
| `get_model(model_id)` | read | Full record: train/holdout periods, fold boundaries, per-fold metrics, best hyperparameters, SHAP importance, input columns |
| `predict(model_id, path? \| records?, max_rows?)` | read | Predictions (and class probabilities) for a file or inline records |
| `explain_model(model_id, path?, top_k?, row_index?)` | read | Global mean \|SHAP\| importance; with `row_index`, a single-row breakdown |
| `compare_models(champion, challenger, path, target, time_column?, benchmark_train?)` | read | [Compare two workspace model IDs](model-risk.md#comparing-two-binary-models) on one labelled holdout, with paired intervals and alert counts |
| `check_stability(model_id, path)` | read | Score and numeric feature [PSI](cli-reference.md#autoxgb-monitor-model-data) for all current rows, with a Markdown report. No target required. |
| `generate_model_card(model_id, intended_use?, limitations?)` | write | Markdown model card saved next to the model |

Resources: `autoxgb://models` (JSON) and `autoxgb://models/{model_id}/card` (Markdown).
Prompt: `walk_forward_study(path, target, time_column)`.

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

Training can take minutes. `train_model` submits a job to a small in-process thread
pool and returns at once with a `job_id`; the client polls `get_job`. Pass
`wait_seconds` (up to 300) to block until a small job finishes. Clients that open a
new stdio session per call (some adapters do) should use `wait_seconds`, because
jobs live in the server process; finished models are always persisted in the
workspace and visible via `list_models`.

### Workspace and safety

| Variable | Default | Purpose |
| --- | --- | --- |
| `AUTOXGB_HOME` | `~/.autoxgb` | Where models (`models/<id>/model.pkl`), metadata (`meta.json`) and model cards are stored |
| `AUTOXGB_ALLOWED_DIRS` | unset | `os.pathsep`-separated allowlist of directories datasets may be read from |
| `AUTOXGB_MCP_WORKERS` | `1` | Concurrent training jobs |

Models are loaded only by id from the workspace, never from a client-supplied path,
because model files are pickles. Over stdio, anything a library prints is redirected
to stderr so it cannot corrupt the protocol stream. The HTTP transport binds to
`127.0.0.1` and has no authentication. See [SECURITY.md](../SECURITY.md).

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
