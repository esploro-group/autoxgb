# AGENTS.md

Notes for coding agents (and humans) working on AutoXGBoost: AutoML for
financial tabular data built around XGBoost, with walk-forward validation,
SHAP, model cards, an MCP server and a Studio web UI.

The PyPI distribution is `autoxgboost`. The import package and the command are
`autoxgb`. Do not install the unrelated PyPI project `autoxgb` in the same
environment: it overwrites the same top-level package.

## Commands

Python 3.12 or 3.13, managed with [uv](https://docs.astral.sh/uv/). These are
the checks `.github/workflows/ci.yml` runs:

```sh
uv sync --all-extras                              # core, dev tools, MLflow/ONNX/LangChain/notebook extras
uv run ruff check src tests examples scripts      # lint
uv run black --check src tests examples scripts   # format check (black src tests examples scripts to fix)
uv run mypy src                                   # type-check
OMP_NUM_THREADS=1 uv run pytest -q                # full suite: 395 tests, about 7 minutes on one core
uv run pytest tests/unit/test_time_series_splitter.py -q   # one file
uv run pytest -m "not slow" -q                    # skip long training tests
uv build && uvx twine check --strict dist/*       # package build, as in the `package` CI job
```

CLI smoke test, as in CI:

```sh
uv run autoxgb --version
uv run autoxgb train examples/sample_classification.csv target --n-trials 2 --output /tmp/smoke
```

Use `--json` with `train`, `validate` or `forecast` for one strict JSON object on
stdout. Check the exit code and keep stderr separate. See [CLI reference](docs/cli-reference.md#machine-readable-results).

Studio UI (Node 22, in `studio-ui/dashboard`):

```sh
npm ci
npm run type-check    # vue-tsc --noEmit
npm run build         # vue-tsc, then vite build
npm run dev           # http://localhost:3000, proxies /api to http://localhost:8000
```

Run the API for the UI with `uv run autoxgb serve --port 8000` (binds 127.0.0.1).

CI runs the Python job on 3.12 and 3.13 with `OMP_NUM_THREADS=1` and
`AUTOXGB_PROGRESS_BAR=0`, then a package build with `twine check`, then the
Studio type-check and build. It also checks that `mcp/server.json` carries the
same version as `src/autoxgb/__init__.py`.

## Layout

- `src/autoxgb/training/trainer.py`: `AutoXGBTrainer`. Holdout or walk-forward
  folds, per-fold preprocessing, the Optuna objective, the final fit, save/load.
- `src/autoxgb/training/optimizer.py`: Optuna search space and study.
- `src/autoxgb/preprocessing/encoder.py`: `AutoEncoder` (type detection, imputation, encoding, scaling).
- `src/autoxgb/validation/`: `TimeSeriesSplitter` and `ModelEvaluator`.
- `src/autoxgb/templates/`: domain templates (`finance.py` has credit scoring and fraud).
- `src/autoxgb/temporal/`: forecasting features and `TemporalForecaster`.
- `src/autoxgb/reporting/`: model cards, dataset diagnostics, bias analysis.
- `src/autoxgb/explainability/`: SHAP.
- `src/autoxgb/workspace.py`: file-based model store (`models/<id>/model.pkl`, `meta.json`) used by the MCP server.
- `src/autoxgb/mcp_server.py`: the 10 MCP tools, resources, prompt and job manager.
- `src/autoxgb/governance/`: governed experiments (ledger, sealed out-of-time holdout, leakage
  checks) and their MCP server, `python -m autoxgb.governance.mcp`. See `docs/ai-native.md`.
- `src/autoxgb/api/server.py`: Studio REST API (FastAPI + SQLite).
- `src/autoxgb/cli/main.py`: Typer CLI (`train`, `explain`, `forecast`, `serve`, `mcp`, ...).
- `src/autoxgb/sklearn.py`, `src/autoxgb/integrations/`: scikit-learn estimators, MLflow, ONNX.
- `studio-ui/dashboard/`: Vue 3 + Vite + Pinia + Tailwind UI.
- `tests/unit/`, `tests/integration/`, `tests/mcp/`, `tests/api/`: tests by area.
- `examples/`: runnable scripts and a notebook; `tests/integration/test_examples.py` smoke-tests some of them.
- `docs/`: Markdown docs; `docs/architecture.md` has a module table.
- `mcp/server.json`: MCP registry metadata.

## Conventions

- Anything that touches time-ordered data must fit preprocessing and models on
  past rows only. If you change validation, add a test that asserts test
  windows start after train windows end (see `tests/unit/test_time_series_splitter.py`).
- Docs and examples quote only metrics produced by code in this repo, with the
  dataset and settings that produced them. Do not invent or round up numbers.
- No advice framing: the library estimates models; it does not recommend
  trades, credit decisions or investments.
- Use synthetic data or data whose licence allows redistribution (or download it at runtime).
- Keep `n_trials` tiny (1 to 3) in tests and mark tests over about 10 s with
  `@pytest.mark.slow`. Tests that need network access must skip cleanly offline.
- New features need a test; bug fixes need a test that failed before the fix.
- Line length 100 (black and ruff). British spelling in docs ("optimise", "licence").
- Commit subjects are short and imperative; one logical change per commit.

## Do not touch

- `.github/workflows/release.yml`, unless the issue is about releases. It
  publishes to PyPI.
- Version numbers (`src/autoxgb/__init__.py`, `mcp/server.json`) and the
  `CHANGELOG.md`: maintainers update it at release time. Add a changelog
  fragment for source changes, using `<issue-or-PR-number>.<type>.md` or
  `+slug.<type>.md` in `changelog.d/` instead (see [fragment conventions](changelog.d/README.md)).
- Metrics quoted in `README.md` and `docs/`, unless you re-ran the code that
  produced them and say so in the PR.
- `uv.lock` and `studio-ui/dashboard/package-lock.json` beyond what your change needs.
- `docs/assets/screenshots/`, unless the issue asks for new screenshots.

## Picking work

- Issues labelled [`agent-ready`](https://github.com/esploro-group/autoxgb/issues?q=is%3Aissue+is%3Aopen+label%3Aagent-ready)
  name the files involved and list "Done when" criteria.
- All open work is on the roadmap board: https://github.com/orgs/esploro-group/projects/1
- Comment on the issue to claim it, keep the PR to one issue, and link it with `Fixes #N`.
- See `CONTRIBUTING.md` for the PR flow.
