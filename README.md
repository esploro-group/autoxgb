<!-- mcp-name: io.github.esploro-group/autoxgb -->
<p align="center">
  <a href="https://github.com/esploro-group"><img src="https://raw.githubusercontent.com/esploro-group/.github/main/profile/assets/logo.svg" alt="Esploro" height="56"></a>
</p>

<h1 align="center">AutoXGBoost</h1>

<p align="center">
  <strong>AutoML for financial tabular data, built around XGBoost.</strong><br>
  Walk-forward validation that does not peek at the future, SHAP explanations, model cards,
  and an MCP server so your AI assistant can run the same workflow.
</p>

<p align="center">
  <a href="https://github.com/esploro-group/autoxgb/actions/workflows/ci.yml"><img src="https://github.com/esploro-group/autoxgb/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-14324f" alt="Python 3.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-b79b52" alt="MIT licence"></a>
  <a href="docs/mcp.md"><img src="https://img.shields.io/badge/MCP-server-14324f" alt="MCP server"></a>
  <img src="https://img.shields.io/badge/status-alpha-b79b52" alt="Status: alpha">
</p>

<p align="center">
  <img src="docs/assets/screenshots/studio-walk-forward.png" alt="AutoXGBoost Studio: out-of-time holdout metrics above the walk-forward fold table for a US Treasury next-week-direction model" width="720">
</p>
<p align="center"><sub>A real run on public US Treasury data. The walk-forward folds used for tuning average ROC AUC 0.54; the untouched out-of-time holdout scores 0.48. The holdout is the number to quote, and here it says there is no edge.</sub></p>

Most AutoML tools score models on a random split. On market, credit and fraud
data, that lets a model learn from the future it is then scored on: a model
tuned on a shuffled 2015-2024 sample has already seen 2024 when it is "tested"
on 2023. The reported accuracy is then a backtest artefact, and it falls
apart in production. AutoXGBoost is opinionated about this. Give it a time
column and every step runs in time order:

- preprocessing is fitted per fold, on past rows only;
- Optuna tunes on expanding-window folds, with an embargo gap;
- the final score comes from an out-of-time holdout that tuning never saw.

The result comes with what a model reviewer will ask for: per-fold metrics,
SHAP explanations and a model card.

**Status: alpha (0.5.0, not yet on PyPI).** The validation core, CLI, Python
and scikit-learn APIs, and MCP server are tested in CI (about 400 tests) and
are what we would point a new user at. The Studio remains a single-user local tool. The Chat and Pipelines views were
removed, and the unused chat and WebSocket endpoints have since been removed
([#356](https://github.com/esploro-group/autoxgb/pull/356)); the pipelines API
is read-only. Walk-forward fold scores used to choose hyperparameters are
optimistic tuning scores, now labelled in the model card, CLI and Studio
([#106](https://github.com/esploro-group/autoxgb/pull/106)). Use the untouched
out-of-time holdout for the final score. Expect breaking changes before 1.0.
See [Roadmap](#roadmap).

## Quickstart

AutoXGBoost is not on PyPI yet (the first release will be published as
`autoxgboost`), so install it from GitHub. You need Python 3.12 or later.
Install it into a fresh virtual environment, and allow a few minutes for the
first install: XGBoost and its dependencies take about 1 GB of disk (on Linux,
XGBoost alone pulls in a roughly 200 MB NCCL library, even on a CPU-only machine).

```bash
python3 -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install "autoxgboost @ git+https://github.com/esploro-group/autoxgb.git"

# public data: UCI "Default of Credit Card Clients" (30,000 rows, CC BY 4.0), downloaded at runtime
python -c "from autoxgb.datasets import fetch_credit_default; fetch_credit_default().to_csv('credit.csv', index=False)"

autoxgb train credit.csv default --n-trials 10 --metric roc_auc
autoxgb explain autoxgb_output/model.pkl credit.csv --n-samples 200
```

After installation, the three commands take about a minute on one CPU core
(`OMP_NUM_THREADS=1`). The runs used all 23 features and 10 Optuna trials.
The trials were tuned on an inner split of the training rows. On the
untouched, stratified 20% holdout, ROC AUC was **0.7717** with the versions
pinned in `uv.lock` (accuracy 0.8178, log loss 0.4347), and 0.7777 from a
fresh `pip install` that resolved newer libraries. Expect small differences
across library versions and platforms. `explain` writes SHAP plots and
`feature_importance.csv` to `explanations/`.

> [!TIP]
> On a shared or busy machine, set `OMP_NUM_THREADS=1` (or another small
> number) before training. XGBoost starts one OpenMP thread per core by
> default, and when the cores are already busy even a 20-row training run can
> take minutes instead of seconds. You can also set `--n-jobs 1` for a
> single training run. See [tuning controls](docs/time-series-validation.md#tuning-controls)
> for fold pruning, parallel trials and GPU selection.

From Python, with a time column (synthetic data, runs in a few seconds):

```python
import numpy as np
import pandas as pd
from autoxgb import AutoXGBTrainer

rng = np.random.default_rng(0)
n = 1000
X = pd.DataFrame({
    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
    "x1": rng.normal(size=n),
    "x2": rng.normal(size=n),
})
y = pd.Series((X["x1"] + rng.normal(size=n) > 0).astype(int), name="target")

trainer = AutoXGBTrainer(task="classification", time_column="date", n_splits=5, gap=5,
                         metric="roc_auc", n_trials=10, random_seed=0)
trainer.fit(X, y)                    # "date" orders the rows and is not a feature
print(trainer.validation_info["description"])   # folds, gap and holdout size
print(trainer.walk_forward_results["mean"])     # mean per-fold (tuning) metrics
print(trainer.training_metrics["roc_auc"])      # out-of-time holdout, scored once
```

Runnable versions of everything on this page are in [examples/](examples/) and
[docs/quickstart.md](docs/quickstart.md).

## Installation

AutoXGBoost will be published on PyPI as **`autoxgboost`**, but **it is not
published yet**: `pip install autoxgboost` will not find it until the first
release ([#10](https://github.com/esploro-group/autoxgb/issues/10)). Until
then, install from GitHub as above, or work from a clone:

```bash
git clone https://github.com/esploro-group/autoxgb.git && cd autoxgb
uv sync                     # add --all-extras for MLflow, ONNX, LangChain and the notebook
uv run autoxgb --version
```

The distribution is `autoxgboost`, but the import package and the command are
both `autoxgb` (`import autoxgb`, `autoxgb train ...`). An `autoxgboost`
command is also installed.

> [!WARNING]
> **Do not install the PyPI package `autoxgb` in the same environment.** It is
> an unrelated, older project. It also installs a top-level `autoxgb` package
> and an `autoxgb` command, so whichever of the two you install last overwrites
> the other's files, and both end up broken. If that has happened, run
> `pip uninstall -y autoxgb autoxgboost` and reinstall `autoxgboost`. We plan to
> rename the import package in a future major version to remove the clash.

## Why AutoXGBoost for finance

**Walk-forward validation by default when time matters.** Pass `time_column`
and AutoXGBoost sorts by it. It holds out the most recent rows (`test_size`,
default 20%) as an out-of-time test, and tunes on `n_splits` expanding-window
folds of the rest. `gap` rows are dropped between each train and test window,
and before the holdout, so overlapping labels or late-arriving outcomes cannot
leak across the boundary. Per-fold metrics are reported with mean and standard
deviation, so you can see whether performance is stable across periods.
[Details](docs/time-series-validation.md).

**Leakage guards in the code, with tests that check them:**

- Encoders and scalers are refitted inside each fold on that fold's training
  rows. The final preprocessor is fitted on the training window only.
- The time column orders the rows but is never a feature.
- Without a time column, hyperparameters are tuned on an inner split of the
  training rows. The holdout you see is scored once, by the final model.
- Forecasting features (lags, rolling statistics, moving averages) on row t
  use values up to t-1 only. Prediction builds them with the same code that
  training used.

**Model cards that a reviewer can read.** `generate_model_card` (MCP),
`Workspace.model_card()` or the Studio writes Markdown. It records the data,
the validation scheme and periods, holdout and per-fold metrics, the top
features by mean |SHAP| on held-out rows, the intended use, and the
limitations. Pair it with per-row SHAP breakdowns for reason codes.

**Checking probabilities.** Binary model cards compare predicted and observed
rates in holdout score bands. For walk-forward models, `calibration="sigmoid"`
or `calibration="isotonic"` fits a mapping on pooled validation folds. The
default is off. In `uv run python examples/credit_scoring.py` (12,000 synthetic
applications, seed 11, 10 trials, four folds split by date), the holdout Brier
score went from 0.055744 to 0.055908 with sigmoid calibration. Lower is
better, so it did slightly worse here. [How to read the comparison](docs/model-risk.md#probability-calibration).

**Reproducing a fit.** `trainer.manifest` records the UTC fit time, package
versions, platform, seed, training row count and time range when available.
The Git commit is the working directory's HEAD at fit time, or null outside
a checkout. Saving again preserves this record. Loading a model warns on
major or minor AutoXGBoost or XGBoost version changes. Older models without a
manifest still load.

The SHA-256 covers the ordered column names and dtypes followed by the
little-endian row hashes from `pd.util.hash_pandas_object(frame, index=False)`.
For tabular fits this is the final training window in fit order, with the
original input columns and target before encoding, excluding holdout and
gap rows. Temporal forecasts use the input timestamps, exogenous columns
and target before lag construction. Compare fingerprints with the same
pandas version. Neither the CSV formatting nor the DataFrame index is used.

**Honest results.** The examples quote only numbers that this code produced,
including unflattering ones. Predicting the weekly direction of the US 10-year
yield from its own history scores an out-of-time ROC AUC of **0.5028**. That
is chance, and the example says so.

## Finance use cases

These describe what the tooling supports. They do not promise results, and
nothing here is credit, trading or investment advice.

| Use case | How AutoXGBoost helps | Be aware |
| --- | --- | --- |
| **Market return research** | [`markets_return_direction`](docs/market-returns.md) estimates forward-return direction or size with period-based purged validation | Research only. Outputs are not trading signals. |
| **Credit scoring / probability of default** | `finance_credit_scoring` template; ROC AUC or log-loss optimisation; out-of-time validation on application date; SHAP per applicant; model card. See [`examples/credit_scoring.py`](examples/credit_scoring.py) and the [UCI notebook](examples/notebooks/credit_default_walkthrough.ipynb) | Drop protected attributes and close proxies yourself (the notebook drops `sex` and `marriage`). Calibrate before using probabilities as PDs |
| **Fraud and anomaly classification** | `finance_fraud_detection` template; walk-forward on transaction time with a `gap` for label delay; precision and recall at an alert budget. See [`examples/fraud_detection.py`](examples/fraud_detection.py) | The fraud template picks a cutoff for a 2% alert budget on training data. Check the actual holdout alert rate on the card. Standard classification metrics still use 0.5 |
| **Return / direction (sign) classification** | Walk-forward tuning with an embargo `gap`, an out-of-time holdout and fold-by-fold metrics. Uses a feature panel built from public FRED data in [`examples/walk_forward_rates.py`](examples/walk_forward_rates.py) | The study above scored chance (0.5028). That is the point of the example: honest validation stops you shipping noise. It is not a trading signal |
| **Single-series forecasting** | `autoxgb forecast`: lag, rolling, calendar and holiday features, quantile intervals, recursive multi-step forecasts | Compare against a naive last-value forecast. On weekly 10-year yields (close to a random walk) the naive forecast had lower 1-step error |

## How it compares

AutoXGBoost is narrower than general AutoML libraries by design. It covers one
model family and spends its effort on validation and documentation. This
comparison reflects our understanding of each project's documented defaults;
corrections are welcome.

| | Plain XGBoost | AutoGluon (Tabular) | FLAML | AutoXGBoost |
| --- | --- | --- | --- | --- |
| Models | XGBoost | Many (GBMs, neural nets, …), stacked ensembles | Many (LightGBM, XGBoost, RF, …) | XGBoost only |
| Hyperparameter search | Bring your own | Opt-in (`hyperparameter_tune_kwargs`); presets and ensembling by default | Yes, cost-frugal | Optuna TPE |
| Time-ordered validation | Bring your own (e.g. `TimeSeriesSplit`) | Pass your own `tuning_data` | `split_type="time"` | Default when `time_column` is set: expanding folds, `gap`, out-of-time holdout |
| Preprocessing | Bring your own (native categorical support) | Automatic | Light, automatic | Automatic, refitted per fold on past rows |
| Explanations | SHAP values via `pred_contribs=True` | Permutation feature importance | Underlying model's feature importances | SHAP (global and per row), saved with the model |
| Model card | No | No | No | Markdown, from the training record |
| AI-assistant interface | No | No | No | MCP server (10 tools) |
| Maturity | Mature, widely used | Mature, widely used | Mature, widely used | Alpha (0.x) |

If you want the best accuracy on a leaderboard, use AutoGluon. If you want fast
search across many learners, use FLAML. Use AutoXGBoost when a reviewer will
ask "how was this validated, and why did it score this applicant that way?".

## Features

| | |
| --- | --- |
| **Preprocessing** | Type detection, imputation, one-hot or label encoding, scaling. Saved with the model, so callers pass raw frames |
| **Tuning** | Optuna TPE over XGBoost hyperparameters. You choose the metric (`roc_auc`, `f1_score`, `log_loss`, `rmse`, …) |
| **Validation** | Random stratified holdout with inner-split tuning, or walk-forward (expanding window, `gap` embargo, per-fold refit) plus an out-of-time holdout |
| **Explainability** | SHAP TreeExplainer: global mean \|SHAP\| and per-row breakdowns, summary and waterfall plots |
| **Governance** | Markdown model cards, dataset diagnostics, bias-analysis helpers |
| **Domain templates** | Finance (credit scoring, fraud), plus retail, manufacturing, healthcare and logistics presets. A template checks for expected columns, flags sensitive ones (protected attributes, direct identifiers), adds domain features and names headline metrics; the fraud template also sets an alert budget. Templates do not set hyperparameters or certify compliance |
| **Forecasting** | `autoxgb forecast`: lag, rolling, seasonal and holiday features for single-series forecasting |
| **Interfaces** | CLI · Python API · scikit-learn estimators · MCP server · Studio web UI |
| **Integrations** | MLflow pyfunc and metrics, ONNX export, Jupyter, OpenAI Agents SDK, LangChain |

## MCP server

`autoxgb mcp` exposes the workflow to Claude, Cursor, VS Code and agent SDKs.
It is built on the official MCP Python SDK and supports stdio and streamable
HTTP.

**Claude Code**

```bash
claude mcp add autoxgb -e AUTOXGB_HOME="$HOME/.autoxgb" -- \
  uvx --from git+https://github.com/esploro-group/autoxgb autoxgb mcp
```

**Claude Desktop**: add this to `claude_desktop_config.json`
(macOS: `~/Library/Application Support/Claude/`, Windows: `%APPDATA%\Claude\`)
and restart the app. Cursor uses the same block in `.cursor/mcp.json`.

```json
{
  "mcpServers": {
    "autoxgb": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/esploro-group/autoxgb", "autoxgb", "mcp"],
      "env": { "AUTOXGB_HOME": "/path/to/workspace", "AUTOXGB_ALLOWED_DIRS": "/path/to/data" }
    }
  }
}
```

Once `autoxgboost` is on PyPI, `uvx autoxgboost mcp` replaces the `--from git+…`
form.

| Tool | |
| --- | --- |
| `profile_dataset` | Shape, types, missingness, likely time columns, class balance |
| `list_domain_templates` | Finance and other domain presets |
| `train_model` | Starts a job (walk-forward if `time_column` is set) and returns a `job_id` |
| `cancel_job` | Request cancellation between trials |
| `get_job` / `list_jobs` | Optuna progress; on completion, holdout metrics, fold summary, top SHAP features |
| `list_models` / `get_model` | Saved models with periods, folds, hyperparameters, metrics |
| `predict` | Predictions and probabilities for a file or inline records |
| `explain_model` | Global SHAP importance or a single-row breakdown |
| `generate_model_card` | Markdown model card saved next to the model |

<p align="center"><img src="docs/assets/screenshots/mcp-session.png" alt="A real MCP client session: profile, train, poll the job, explain, model card" width="560"></p>

Training is asynchronous: `train_model` returns a job id, and `get_job`
reports progress such as `trial 3/10, best roc_auc 0.5415`. Configs for VS Code
and HTTP, the safety model (workspace, allowlist) and the registry metadata
are in [docs/mcp.md](docs/mcp.md) and [`mcp/server.json`](mcp/server.json).

## Use it from Claude Code or Codex

The repository is also a plugin for Claude Code and Codex. It starts both MCP servers
(`autoxgb mcp` and the governed server) and adds skills for training a governed model,
reviewing a model, and writing its model card. Install AutoXGBoost, then the plugin:

```bash
uv tool install git+https://github.com/esploro-group/autoxgb
claude plugin marketplace add esploro-group/autoxgb
claude plugin install autoxgb@autoxgb
# Codex: codex plugin marketplace add esploro-group/autoxgb && codex plugin add autoxgb@autoxgb
```

Setup for Codex, Cursor and Gemini CLI, a worked session and troubleshooting are in
[docs/agent-harnesses.md](docs/agent-harnesses.md).

## Using autoxgb from an AI agent

An agent can fit hundreds of models in an afternoon and report the best
validation score. `autoxgb.governance` keeps that search honest. It counts every
fit in an experiment ledger, blocks fits that leak, and keeps the out-of-time
holdout sealed until it is unsealed once for the chosen model. Refusals are
structured (`error.code`, `error.next_actions`), so the agent can fix the problem
itself.

```python
from autoxgb.governance import GovernedExperiment, LeakageError

exp = GovernedExperiment.start(
    "loans.csv", "default", time_column="application_date", holdout_start="2024-01-01"
)
try:
    fit = exp.fit(n_trials=10)
except LeakageError as err:             # e.g. a post-dated or label-derived column
    print(err.to_dict()["error"])       # code LEAKAGE_DETECTED, findings, columns_to_drop
    fit = exp.fit(n_trials=10, drop_columns=err.report.columns_to_drop)
exp.unseal(fit["model_id"], reason="best walk-forward AUC")  # once; a second call is refused
exp.model_card(fit["model_id"])         # card + inventory record with fit and trial counts
```

The same loop is available as MCP tools (`start_experiment`, `check_leakage`,
`fit`, `experiment_report`, `unseal_holdout`, `model_card`) from
`python -m autoxgb.governance.mcp`, which shares the workspace with
`autoxgb mcp`, and in the shell as
[`autoxgb experiment`](docs/cli-reference.md#autoxgb-experiment). It takes `--json`,
as do `train`, `validate`, `forecast`, `compare` and `inventory`.
[`llms.txt`](llms.txt) gives agents a map of the docs, and
[docs/ai-native.md](docs/ai-native.md) has the design and the roadmap.

The leakage checks are heuristics. They catch label copies, strong
single-column proxies, post-dated columns, identifiers and row counters. They
cannot reliably detect arbitrary features computed with future information
upstream. The [leakage research benchmark](research/leakage/README.md)
([#371](https://github.com/esploro-group/autoxgb/pull/371),
[#384](https://github.com/esploro-group/autoxgb/pull/384)) evaluates a
shift-based detector, but it can also flag legitimate autocorrelated
features. The detector remains research-only, not a default check.

## Integrations

| | Example |
| --- | --- |
| scikit-learn | `from autoxgb.sklearn import AutoXGBClassifier`: `fit`, `predict_proba`, `classes_`, `clone`-able |
| MLflow | `log_to_mlflow(trainer, input_example=X.head())` logs params, holdout and `wf_*` per-fold metrics, the model card and a raw-frame pyfunc |
| ONNX | `export_onnx(trainer, "model.onnx")` supports uncalibrated models. Calibrated models require native save/load or MLflow. |
| Jupyter | [`credit_default_walkthrough.ipynb`](examples/notebooks/credit_default_walkthrough.ipynb): UCI credit default → train → SHAP → model card → MLflow → ONNX |
| OpenAI Agents SDK | [`examples/agents/openai_agents_mcp.py`](examples/agents/openai_agents_mcp.py) |
| LangChain / LangGraph | [`examples/agents/langchain_mcp.py`](examples/agents/langchain_mcp.py) |

Details: [docs/integrations.md](docs/integrations.md).

**Used by [shadowdesk](https://github.com/esploro-group/shadowdesk).** shadowdesk loads a model from an autoxgb workspace (`Workspace.get_model` and `Workspace.predict`), uses its scores to filter trade proposals, and records the model card's SHA-256 with every decision that used the model.

## Studio

A local web UI over the same engine. Upload a CSV, pick a target and a time
column, and watch the Optuna trials. Then read the fold table, SHAP values and
the model card. Saved models can be activated, downloaded and test-scored from
JSON rows.

From a clone, with [uv](https://docs.astral.sh/uv/) and Node 22:

```bash
uv run autoxgb serve --port 8000                                   # API, binds 127.0.0.1
cd studio-ui/dashboard && npm ci && npm run dev                    # http://localhost:3000
```

The API has no authentication. It accepts browser requests only from the
Studio's own origin (`http://localhost:3000`); if you serve the UI from
somewhere else, allow it with `autoxgb serve --cors-origin <origin>`. See the
[Studio guide](docs/studio-guide.md).

<table>
  <tr>
    <td><img src="docs/assets/screenshots/studio-training.png" alt="Training with live Optuna progress"></td>
    <td><img src="docs/assets/screenshots/studio-shap.png" alt="SHAP importance on held-out rows, UCI credit default"></td>
  </tr>
  <tr>
    <td align="center">Training: live trial progress</td>
    <td align="center">SHAP on held-out rows (UCI credit default)</td>
  </tr>
  <tr>
    <td><img src="docs/assets/screenshots/studio-model-card.png" alt="Generated model card"></td>
    <td><img src="docs/assets/screenshots/studio-models.png" alt="Saved models with their holdout metrics"></td>
  </tr>
  <tr>
    <td align="center">Model card, generated from the experiment and downloadable as Markdown</td>
    <td align="center">Saved models: activate, download, test-score</td>
  </tr>
</table>

## Architecture

```mermaid
flowchart LR
    CLI[autoxgb CLI] --> ENG
    PY[Python / sklearn API] --> ENG
    MCP[MCP server] --> WS[(workspace)] --> ENG
    UI[Studio UI] -->|REST| API[FastAPI + SQLite] --> ENG
    subgraph ENG[Engine]
      direction LR
      PRE[AutoEncoder] --> VAL[walk-forward folds + gap<br/>out-of-time holdout] --> OPT[Optuna] --> XGB[XGBoost]
    end
    XGB --> SHAP[SHAP] & CARD[Model card] & EXPORT[MLflow · ONNX]
```

See [docs/architecture.md](docs/architecture.md).

## Documentation

- [Quickstart](docs/quickstart.md)
- [Walk-forward validation](docs/time-series-validation.md)
- [Model review and reproducibility](docs/model-risk.md)
- [CLI reference](docs/cli-reference.md)
- [MCP server](docs/mcp.md)
- [AI-native modelling: ledger, sealed holdout, leakage checks](docs/ai-native.md)
- [Coding agents: Claude Code, Codex, Cursor, Gemini CLI](docs/agent-harnesses.md)
- [Integrations](docs/integrations.md)
- [Data handling](docs/data-handling.md)
- [Threat model: Studio API and MCP server](docs/threat-model.md)
- [Versioning and compatibility](docs/versioning.md)
- [Studio guide](docs/studio-guide.md)
- [Architecture](docs/architecture.md)
- [Examples](examples/README.md)
- [Roadmap](docs/roadmap.md)
- [Changelog](CHANGELOG.md)

## Roadmap

Planned work is grouped into milestones and tracked on the
[board](https://github.com/orgs/esploro-group/projects/1). See
[docs/roadmap.md](docs/roadmap.md) for the direction in prose.

## Contributing

Contributions are welcome, from code to a review of the model card by someone
who works in model risk.

1. Pick an issue. [Good first issues](https://github.com/esploro-group/autoxgb/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
   are small and self-contained; [`roadmap`](https://github.com/esploro-group/autoxgb/issues?q=is%3Aissue+is%3Aopen+label%3Aroadmap)
   issues are larger pieces to own end to end; `domain-review` and `research`
   issues need finance or statistics knowledge more than code. Everything is
   on the [board](https://github.com/orgs/esploro-group/projects/1).
2. Comment on the issue to claim it.
3. Set up and run the checks (about 7 minutes for the full suite):

   ```bash
   git clone https://github.com/esploro-group/autoxgb.git && cd autoxgb
   uv sync --all-extras
   OMP_NUM_THREADS=1 uv run pytest -q
   uv run ruff check src tests examples scripts && uv run black --check src tests examples scripts && uv run mypy src
   ```

4. Open a pull request that links the issue with `Fixes #N`. Draft PRs are
   fine if you want early feedback.

[CONTRIBUTING.md](CONTRIBUTING.md) has the details and the ground rules for
finance-facing code: no look-ahead, no invented numbers, no advice framing.
[AGENTS.md](AGENTS.md) lists the layout, commands and conventions in one place.
This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Please report vulnerabilities privately to **hello@esploro.group**, not in
public issues. See [SECURITY.md](SECURITY.md). Note that `model.pkl` files are
pickles: load only models you trust.

## Further reading

[*Governed by Design*](https://github.com/esploro-group/governed-by-design) is an open book series from Esploro Group Press on building compliant AI agents in financial services. These chapters discuss the problems this project addresses:

- *Governance & Risk*, Chapter 4: [Model Risk Management (SS1/23)](https://esploro-group.github.io/governed-by-design/governance/gov-4/)

The book's [tools page](https://esploro-group.github.io/governed-by-design/tools/) lists this project next to open-source alternatives.

<!-- contributors:start -->
## Contributors

Thank you to everyone who has contributed:

<a href="https://github.com/Wareeday" title="Wareeday"><img src="https://github.com/Wareeday.png?size=96" width="48" height="48" alt="Wareeday"></a> <a href="https://github.com/iannini25" title="iannini25"><img src="https://github.com/iannini25.png?size=96" width="48" height="48" alt="iannini25"></a> <a href="https://github.com/musaaak" title="musaaak"><img src="https://github.com/musaaak.png?size=96" width="48" height="48" alt="musaaak"></a> <a href="https://github.com/CAOShurong" title="CAOShurong"><img src="https://github.com/CAOShurong.png?size=96" width="48" height="48" alt="CAOShurong"></a> <a href="https://github.com/suirindo" title="suirindo"><img src="https://github.com/suirindo.png?size=96" width="48" height="48" alt="suirindo"></a> <a href="https://github.com/hunkyukang" title="hunkyukang"><img src="https://github.com/hunkyukang.png?size=96" width="48" height="48" alt="hunkyukang"></a> <a href="https://github.com/kuldeep811p" title="kuldeep811p"><img src="https://github.com/kuldeep811p.png?size=96" width="48" height="48" alt="kuldeep811p"></a> <a href="https://github.com/namandeeptripathi" title="namandeeptripathi"><img src="https://github.com/namandeeptripathi.png?size=96" width="48" height="48" alt="namandeeptripathi"></a> <a href="https://github.com/anjalisrgi" title="anjalisrgi"><img src="https://github.com/anjalisrgi.png?size=96" width="48" height="48" alt="anjalisrgi"></a> <a href="https://github.com/Yurii201811" title="Yurii201811"><img src="https://github.com/Yurii201811.png?size=96" width="48" height="48" alt="Yurii201811"></a> <a href="https://github.com/MeteHanYilmaz0" title="MeteHanYilmaz0"><img src="https://github.com/MeteHanYilmaz0.png?size=96" width="48" height="48" alt="MeteHanYilmaz0"></a> <a href="https://github.com/AnkitPandit120" title="AnkitPandit120"><img src="https://github.com/AnkitPandit120.png?size=96" width="48" height="48" alt="AnkitPandit120"></a> <a href="https://github.com/praveenkumar010" title="praveenkumar010"><img src="https://github.com/praveenkumar010.png?size=96" width="48" height="48" alt="praveenkumar010"></a> <a href="https://github.com/Fzufixer" title="Fzufixer"><img src="https://github.com/Fzufixer.png?size=96" width="48" height="48" alt="Fzufixer"></a> <a href="https://github.com/neelmali182" title="neelmali182"><img src="https://github.com/neelmali182.png?size=96" width="48" height="48" alt="neelmali182"></a> <a href="https://github.com/t3hj" title="t3hj"><img src="https://github.com/t3hj.png?size=96" width="48" height="48" alt="t3hj"></a><a href="https://github.com/Pybsama" title="Pybsama"><img src="https://github.com/Pybsama.png?size=96" width="48" height="48" alt="Pybsama"></a><a href="https://github.com/mydd7" title="mydd7"><img src="https://github.com/mydd7.png?size=96" width="48" height="48" alt="mydd7"></a><a href="https://github.com/rajvveer" title="rajvveer"><img src="https://github.com/rajvveer.png?size=96" width="48" height="48" alt="rajvveer"></a><a href="https://github.com/SaltGardenia" title="SaltGardenia"><img src="https://github.com/SaltGardenia.png?size=96" width="48" height="48" alt="SaltGardenia"></a><a href="https://github.com/shivasync0" title="shivasync0"><img src="https://github.com/shivasync0.png?size=96" width="48" height="48" alt="shivasync0"></a><a href="https://github.com/mruthyunjayar07" title="mruthyunjayar07"><img src="https://github.com/mruthyunjayar07.png?size=96" width="48" height="48" alt="mruthyunjayar07"></a><a href="https://github.com/k48561276-a11y" title="k48561276-a11y"><img src="https://github.com/k48561276-a11y.png?size=96" width="48" height="48" alt="k48561276-a11y"></a><a href="https://github.com/dheerajc8073" title="dheerajc8073"><img src="https://github.com/dheerajc8073.png?size=96" width="48" height="48" alt="dheerajc8073"></a><a href="https://github.com/yashnimde-ship-it" title="yashnimde-ship-it"><img src="https://github.com/yashnimde-ship-it.png?size=96" width="48" height="48" alt="yashnimde-ship-it"></a><a href="https://github.com/Shaunakrane914" title="Shaunakrane914"><img src="https://github.com/Shaunakrane914.png?size=96" width="48" height="48" alt="Shaunakrane914"></a><a href="https://github.com/timothyanderson096-ocdealcheck" title="timothyanderson096-ocdealcheck"><img src="https://github.com/timothyanderson096-ocdealcheck.png?size=96" width="48" height="48" alt="timothyanderson096-ocdealcheck"></a><a href="https://github.com/Dimpi79" title="Dimpi79"><img src="https://github.com/Dimpi79.png?size=96" width="48" height="48" alt="Dimpi79"></a><a href="https://github.com/VaibhavRajDwivedi" title="VaibhavRajDwivedi"><img src="https://github.com/VaibhavRajDwivedi.png?size=96" width="48" height="48" alt="VaibhavRajDwivedi"></a><a href="https://github.com/namanraii" title="namanraii"><img src="https://github.com/namanraii.png?size=96" width="48" height="48" alt="namanraii"></a><a href="https://github.com/sapeya-dev" title="sapeya-dev"><img src="https://github.com/sapeya-dev.png?size=96" width="48" height="48" alt="sapeya-dev"></a><a href="https://github.com/demirgitbuh" title="demirgitbuh"><img src="https://github.com/demirgitbuh.png?size=96" width="48" height="48" alt="demirgitbuh"></a><a href="https://github.com/kadnaoui" title="kadnaoui"><img src="https://github.com/kadnaoui.png?size=96" width="48" height="48" alt="kadnaoui"></a><a href="https://github.com/barkya28" title="barkya28"><img src="https://github.com/barkya28.png?size=96" width="48" height="48" alt="barkya28"></a><a href="https://github.com/vidde7" title="vidde7"><img src="https://github.com/vidde7.png?size=96" width="48" height="48" alt="vidde7"></a><a href="https://github.com/nosmile99" title="nosmile99"><img src="https://github.com/nosmile99.png?size=96" width="48" height="48" alt="nosmile99"></a><a href="https://github.com/aaronaguda30" title="aaronaguda30"><img src="https://github.com/aaronaguda30.png?size=96" width="48" height="48" alt="aaronaguda30"></a><a href="https://github.com/theayusharma" title="theayusharma"><img src="https://github.com/theayusharma.png?size=96" width="48" height="48" alt="theayusharma"></a><a href="https://github.com/gouthamd077-design" title="gouthamd077-design"><img src="https://github.com/gouthamd077-design.png?size=96" width="48" height="48" alt="gouthamd077-design"></a><a href="https://github.com/tanujp99" title="tanujp99"><img src="https://github.com/tanujp99.png?size=96" width="48" height="48" alt="tanujp99"></a><a href="https://github.com/saigalgarima" title="saigalgarima"><img src="https://github.com/saigalgarima.png?size=96" width="48" height="48" alt="saigalgarima"></a><a href="https://github.com/maxlongartist" title="maxlongartist"><img src="https://github.com/maxlongartist.png?size=96" width="48" height="48" alt="maxlongartist"></a><a href="https://github.com/dantebo3010" title="dantebo3010"><img src="https://github.com/dantebo3010.png?size=96" width="48" height="48" alt="dantebo3010"></a><a href="https://github.com/Rainly0926" title="Rainly0926"><img src="https://github.com/Rainly0926.png?size=96" width="48" height="48" alt="Rainly0926"></a><a href="https://github.com/statertly2020" title="statertly2020"><img src="https://github.com/statertly2020.png?size=96" width="48" height="48" alt="statertly2020"></a><a href="https://github.com/kumailx051" title="kumailx051"><img src="https://github.com/kumailx051.png?size=96" width="48" height="48" alt="kumailx051"></a><a href="https://github.com/zjh2008" title="zjh2008"><img src="https://github.com/zjh2008.png?size=96" width="48" height="48" alt="zjh2008"></a><a href="https://github.com/VENKATESH7569" title="VENKATESH7569"><img src="https://github.com/VENKATESH7569.png?size=96" width="48" height="48" alt="VENKATESH7569"></a><a href="https://github.com/jekooo2814" title="jekooo2814"><img src="https://github.com/jekooo2814.png?size=96" width="48" height="48" alt="jekooo2814"></a><a href="https://github.com/dchaudhari7177" title="dchaudhari7177"><img src="https://github.com/dchaudhari7177.png?size=96" width="48" height="48" alt="dchaudhari7177"></a><a href="https://github.com/sai2snehith" title="sai2snehith"><img src="https://github.com/sai2snehith.png?size=96" width="48" height="48" alt="sai2snehith"></a><a href="https://github.com/RafalW3bCraft" title="RafalW3bCraft"><img src="https://github.com/RafalW3bCraft.png?size=96" width="48" height="48" alt="RafalW3bCraft"></a><a href="https://github.com/k9ddo" title="k9ddo"><img src="https://github.com/k9ddo.png?size=96" width="48" height="48" alt="k9ddo"></a><a href="https://github.com/pizzaeaterman10" title="pizzaeaterman10"><img src="https://github.com/pizzaeaterman10.png?size=96" width="48" height="48" alt="pizzaeaterman10"></a><a href="https://github.com/notsomeonebutnoone" title="notsomeonebutnoone"><img src="https://github.com/notsomeonebutnoone.png?size=96" width="48" height="48" alt="notsomeonebutnoone"></a><a href="https://github.com/Codewhizz01" title="Codewhizz01"><img src="https://github.com/Codewhizz01.png?size=96" width="48" height="48" alt="Codewhizz01"></a><a href="https://github.com/chenxiaokeng666-prog" title="chenxiaokeng666-prog"><img src="https://github.com/chenxiaokeng666-prog.png?size=96" width="48" height="48" alt="chenxiaokeng666-prog"></a><a href="https://github.com/sunny-chokshi" title="sunny-chokshi"><img src="https://github.com/sunny-chokshi.png?size=96" width="48" height="48" alt="sunny-chokshi"></a><a href="https://github.com/yonyonyong-web" title="yonyonyong-web"><img src="https://github.com/yonyonyong-web.png?size=96" width="48" height="48" alt="yonyonyong-web"></a><a href="https://github.com/guestgituser67" title="guestgituser67"><img src="https://github.com/guestgituser67.png?size=96" width="48" height="48" alt="guestgituser67"></a><a href="https://github.com/KangW1201" title="KangW1201"><img src="https://github.com/KangW1201.png?size=96" width="48" height="48" alt="KangW1201"></a><a href="https://github.com/shubhansh13" title="shubhansh13"><img src="https://github.com/shubhansh13.png?size=96" width="48" height="48" alt="shubhansh13"></a><a href="https://github.com/shishir-katakam" title="shishir-katakam"><img src="https://github.com/shishir-katakam.png?size=96" width="48" height="48" alt="shishir-katakam"></a><a href="https://github.com/Pruuingoo" title="Pruuingoo"><img src="https://github.com/Pruuingoo.png?size=96" width="48" height="48" alt="Pruuingoo"></a><a href="https://github.com/Rishigit222" title="Rishigit222"><img src="https://github.com/Rishigit222.png?size=96" width="48" height="48" alt="Rishigit222"></a><a href="https://github.com/Aishwari2" title="Aishwari2"><img src="https://github.com/Aishwari2.png?size=96" width="48" height="48" alt="Aishwari2"></a><a href="https://github.com/jaibaranwal" title="jaibaranwal"><img src="https://github.com/jaibaranwal.png?size=96" width="48" height="48" alt="jaibaranwal"></a><a href="https://github.com/Asra-jml" title="Asra-jml"><img src="https://github.com/Asra-jml.png?size=96" width="48" height="48" alt="Asra-jml"></a><a href="https://github.com/Krshs90" title="Krshs90"><img src="https://github.com/Krshs90.png?size=96" width="48" height="48" alt="Krshs90"></a><a href="https://github.com/Amidotcom99" title="Amidotcom99"><img src="https://github.com/Amidotcom99.png?size=96" width="48" height="48" alt="Amidotcom99"></a><a href="https://github.com/zigma51" title="zigma51"><img src="https://github.com/zigma51.png?size=96" width="48" height="48" alt="zigma51"></a><a href="https://github.com/ahmetunay" title="ahmetunay"><img src="https://github.com/ahmetunay.png?size=96" width="48" height="48" alt="ahmetunay"></a><a href="https://github.com/rojhaturek" title="rojhaturek"><img src="https://github.com/rojhaturek.png?size=96" width="48" height="48" alt="rojhaturek"></a><a href="https://github.com/ethan0714" title="ethan0714"><img src="https://github.com/ethan0714.png?size=96" width="48" height="48" alt="ethan0714"></a><a href="https://github.com/Aahil-Riyaz" title="Aahil-Riyaz"><img src="https://github.com/Aahil-Riyaz.png?size=96" width="48" height="48" alt="Aahil-Riyaz"></a><a href="https://github.com/aditya0015raj" title="aditya0015raj"><img src="https://github.com/aditya0015raj.png?size=96" width="48" height="48" alt="aditya0015raj"></a><a href="https://github.com/ganesk1298" title="ganesk1298"><img src="https://github.com/ganesk1298.png?size=96" width="48" height="48" alt="ganesk1298"></a><a href="https://github.com/ravshanbek-ds" title="ravshanbek-ds"><img src="https://github.com/ravshanbek-ds.png?size=96" width="48" height="48" alt="ravshanbek-ds"></a><a href="https://github.com/abdelrahmanwesamgad" title="abdelrahmanwesamgad"><img src="https://github.com/abdelrahmanwesamgad.png?size=96" width="48" height="48" alt="abdelrahmanwesamgad"></a><a href="https://github.com/NoobPvPerL" title="NoobPvPerL"><img src="https://github.com/NoobPvPerL.png?size=96" width="48" height="48" alt="NoobPvPerL"></a><a href="https://github.com/osamaPY" title="osamaPY"><img src="https://github.com/osamaPY.png?size=96" width="48" height="48" alt="osamaPY"></a><a href="https://github.com/gaminbhoot" title="gaminbhoot"><img src="https://github.com/gaminbhoot.png?size=96" width="48" height="48" alt="gaminbhoot"></a><a href="https://github.com/Shivadarshan-HM" title="Shivadarshan-HM"><img src="https://github.com/Shivadarshan-HM.png?size=96" width="48" height="48" alt="Shivadarshan-HM"></a><a href="https://github.com/PiyushNile1509" title="PiyushNile1509"><img src="https://github.com/PiyushNile1509.png?size=96" width="48" height="48" alt="PiyushNile1509"></a><a href="https://github.com/porply1" title="porply1"><img src="https://github.com/porply1.png?size=96" width="48" height="48" alt="porply1"></a><a href="https://github.com/gvdnikhil" title="gvdnikhil"><img src="https://github.com/gvdnikhil.png?size=96" width="48" height="48" alt="gvdnikhil"></a><a href="https://github.com/devuser1993" title="devuser1993"><img src="https://github.com/devuser1993.png?size=96" width="48" height="48" alt="devuser1993"></a><a href="https://github.com/ru0608" title="ru0608"><img src="https://github.com/ru0608.png?size=96" width="48" height="48" alt="ru0608"></a><a href="https://github.com/chandanKumar-k" title="chandanKumar-k"><img src="https://github.com/chandanKumar-k.png?size=96" width="48" height="48" alt="chandanKumar-k"></a><a href="https://github.com/IamWasee" title="IamWasee"><img src="https://github.com/IamWasee.png?size=96" width="48" height="48" alt="IamWasee"></a><a href="https://github.com/KaranDev316" title="KaranDev316"><img src="https://github.com/KaranDev316.png?size=96" width="48" height="48" alt="KaranDev316"></a><a href="https://github.com/Anshieee" title="Anshieee"><img src="https://github.com/Anshieee.png?size=96" width="48" height="48" alt="Anshieee"></a><a href="https://github.com/ShashankS1011" title="ShashankS1011"><img src="https://github.com/ShashankS1011.png?size=96" width="48" height="48" alt="ShashankS1011"></a><a href="https://github.com/pravinsah14" title="pravinsah14"><img src="https://github.com/pravinsah14.png?size=96" width="48" height="48" alt="pravinsah14"></a><a href="https://github.com/gaffywakeel" title="gaffywakeel"><img src="https://github.com/gaffywakeel.png?size=96" width="48" height="48" alt="gaffywakeel"></a><a href="https://github.com/Sherifelshryf" title="Sherifelshryf"><img src="https://github.com/Sherifelshryf.png?size=96" width="48" height="48" alt="Sherifelshryf"></a> <a href="https://github.com/zt90nqm" title="zt90nqm"><img src="https://github.com/zt90nqm.png?size=96" width="48" height="48" alt="zt90nqm"></a><a href="https://github.com/iam-shivanshu" title="iam-shivanshu"><img src="https://github.com/iam-shivanshu.png?size=96" width="48" height="48" alt="iam-shivanshu"></a><a href="https://github.com/briandicky09" title="briandicky09"><img src="https://github.com/briandicky09.png?size=96" width="48" height="48" alt="briandicky09"></a><a href="https://github.com/aftab-ansari2005" title="aftab-ansari2005"><img src="https://github.com/aftab-ansari2005.png?size=96" width="48" height="48" alt="aftab-ansari2005"></a><a href="https://github.com/PushkarSingh20" title="PushkarSingh20"><img src="https://github.com/PushkarSingh20.png?size=96" width="48" height="48" alt="PushkarSingh20"></a><a href="https://github.com/Lohith2117" title="Lohith2117"><img src="https://github.com/Lohith2117.png?size=96" width="48" height="48" alt="Lohith2117"></a><a href="https://github.com/Akash-C17" title="Akash-C17"><img src="https://github.com/Akash-C17.png?size=96" width="48" height="48" alt="Akash-C17"></a><a href="https://github.com/chiragdhunna" title="chiragdhunna"><img src="https://github.com/chiragdhunna.png?size=96" width="48" height="48" alt="chiragdhunna"></a><a href="https://github.com/zhuzihao0912-ui" title="zhuzihao0912-ui"><img src="https://github.com/zhuzihao0912-ui.png?size=96" width="48" height="48" alt="zhuzihao0912-ui"></a><a href="https://github.com/abhisheksingh063" title="abhisheksingh063"><img src="https://github.com/abhisheksingh063.png?size=96" width="48" height="48" alt="abhisheksingh063"></a><a href="https://github.com/kvikitareddy-git" title="kvikitareddy-git"><img src="https://github.com/kvikitareddy-git.png?size=96" width="48" height="48" alt="kvikitareddy-git"></a><a href="https://github.com/paridagourav-sys" title="paridagourav-sys"><img src="https://github.com/paridagourav-sys.png?size=96" width="48" height="48" alt="paridagourav-sys"></a><a href="https://github.com/JoseFernandoMunguiaZertuche" title="JoseFernandoMunguiaZertuche"><img src="https://github.com/JoseFernandoMunguiaZertuche.png?size=96" width="48" height="48" alt="JoseFernandoMunguiaZertuche"></a><a href="https://github.com/Alberto7131" title="Alberto7131"><img src="https://github.com/Alberto7131.png?size=96" width="48" height="48" alt="Alberto7131"></a><a href="https://github.com/gravion-ux" title="gravion-ux"><img src="https://github.com/gravion-ux.png?size=96" width="48" height="48" alt="gravion-ux"></a><a href="https://github.com/faizmd26" title="faizmd26"><img src="https://github.com/faizmd26.png?size=96" width="48" height="48" alt="faizmd26"></a><a href="https://github.com/neilangelomartinez" title="neilangelomartinez"><img src="https://github.com/neilangelomartinez.png?size=96" width="48" height="48" alt="neilangelomartinez"></a><a href="https://github.com/JayadityaVetsa" title="JayadityaVetsa"><img src="https://github.com/JayadityaVetsa.png?size=96" width="48" height="48" alt="JayadityaVetsa"></a> <a href="https://github.com/Alexander683" title="Alexander683"><img src="https://github.com/Alexander683.png?size=96" width="48" height="48" alt="Alexander683"></a><a href="https://github.com/suruvu-sreevardhan" title="suruvu-sreevardhan"><img src="https://github.com/suruvu-sreevardhan.png?size=96" width="48" height="48" alt="suruvu-sreevardhan"></a><a href="https://github.com/dkshrai" title="dkshrai"><img src="https://github.com/dkshrai.png?size=96" width="48" height="48" alt="dkshrai"></a><a href="https://github.com/kindragos" title="kindragos"><img src="https://github.com/kindragos.png?size=96" width="48" height="48" alt="kindragos"></a><a href="https://github.com/Vishalattri2110" title="Vishalattri2110"><img src="https://github.com/Vishalattri2110.png?size=96" width="48" height="48" alt="Vishalattri2110"></a><a href="https://github.com/Sinchu-xD" title="Sinchu-xD"><img src="https://github.com/Sinchu-xD.png?size=96" width="48" height="48" alt="Sinchu-xD"></a><a href="https://github.com/Viraj-Anand" title="Viraj-Anand"><img src="https://github.com/Viraj-Anand.png?size=96" width="48" height="48" alt="Viraj-Anand"></a><a href="https://github.com/rajkksns" title="rajkksns"><img src="https://github.com/rajkksns.png?size=96" width="48" height="48" alt="rajkksns"></a><a href="https://github.com/diversfn" title="diversfn"><img src="https://github.com/diversfn.png?size=96" width="48" height="48" alt="diversfn"></a><a href="https://github.com/Tushar7777op" title="Tushar7777op"><img src="https://github.com/Tushar7777op.png?size=96" width="48" height="48" alt="Tushar7777op"></a><a href="https://github.com/zainhaidar16" title="zainhaidar16"><img src="https://github.com/zainhaidar16.png?size=96" width="48" height="48" alt="zainhaidar16"></a><a href="https://github.com/ihprokinguni2042-crypto" title="ihprokinguni2042-crypto"><img src="https://github.com/ihprokinguni2042-crypto.png?size=96" width="48" height="48" alt="ihprokinguni2042-crypto"></a><a href="https://github.com/JoelObinnaEze" title="JoelObinnaEze"><img src="https://github.com/JoelObinnaEze.png?size=96" width="48" height="48" alt="JoelObinnaEze"></a><a href="https://github.com/Ayushsingh0002" title="Ayushsingh0002"><img src="https://github.com/Ayushsingh0002.png?size=96" width="48" height="48" alt="Ayushsingh0002"></a>

Want to join them? Pick a [good first issue](https://github.com/esploro-group/autoxgb/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee), comment to claim it, and see [CONTRIBUTING.md](CONTRIBUTING.md).
Your merged work also counts toward **[Esploro talent](https://github.com/esploro-group/talent)**, the hub where organisations find and hire people who have shipped esploro-group projects.
<!-- contributors:end -->

## Licence

[MIT](LICENSE) © Skelf Research Limited and the AutoXGBoost contributors

## Part of Esploro

AutoXGBoost is one of a set of open tools for finance teams from [Esploro](https://github.com/esploro-group).

| Project | |
| --- | --- |
| [sigc](https://github.com/esploro-group/sigc) | The quant's compiler: write an alpha idea in a small signal language, then backtest it and run it in production on the same Rust runtime |
| [closegate](https://github.com/esploro-group/closegate) | The policy chokepoint for finance AI agents: one gate for every write, with segregation of duties, materiality rules, human sign-off and an append-only audit log |
| [bondfoundry](https://github.com/esploro-group/bondfoundry) | An AI assistant for the buy-side fixed-income desk: bond pricing and risk, FIX order checks, and policy-gated MCP tools |
