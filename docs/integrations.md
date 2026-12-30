# Integrations

Each integration below has a runnable example and a test. Optional dependencies
are grouped into extras, so the core install stays small.

| Integration | Extra | Example | Test |
| --- | --- | --- | --- |
| scikit-learn estimator API | (core) | below | `tests/unit/test_sklearn_api.py` |
| MLflow (pyfunc + metrics + model card) | `mlflow` | notebook §6 | `tests/integration/test_integrations.py` |
| ONNX export | `onnx` | notebook §7 | `tests/integration/test_integrations.py` |
| Jupyter notebook (UCI credit default) | `notebook` | `examples/notebooks/credit_default_walkthrough.ipynb` | executed with `nbconvert` |
| MCP server (Claude, Cursor, VS Code) | (core) | [docs/mcp.md](mcp.md) | `tests/mcp/test_mcp_server.py` |
| OpenAI Agents SDK, via MCP | none (bring `openai-agents`) | `examples/agents/openai_agents_mcp.py` | smoke-run, lists all 10 tools |
| LangChain / LangGraph, via MCP | `langchain` | `examples/agents/langchain_mcp.py` | smoke-run, trains and writes a model card |

Install everything with `uv sync --all-extras`.

## scikit-learn

`AutoXGBClassifier` and `AutoXGBRegressor` wrap `AutoXGBTrainer` in the
scikit-learn estimator interface (`fit`, `predict`, `predict_proba`, `classes_`,
`get_params` / `set_params`, `clone`). Preprocessing is fitted inside `fit`, so
the estimator takes the raw frame, including string columns.

```python
from autoxgb.sklearn import AutoXGBClassifier

clf = AutoXGBClassifier(n_trials=20, metric="roc_auc", time_column="date", n_splits=5, gap=5)
clf.fit(X, y)                      # X still contains the "date" column
proba = clf.predict_proba(X_new)[:, 1]
clf.walk_forward_results_          # per-fold metrics for the chosen hyperparameters
clf.best_params_, clf.booster_     # tuned params and the raw xgboost.Booster
```

Because the estimator tunes itself, putting it inside `GridSearchCV` or
`cross_val_score` nests one search inside another. That is valid but slow.

## MLflow

```python
import mlflow
from autoxgb.integrations.mlflow import log_to_mlflow

with mlflow.start_run():
    info = log_to_mlflow(trainer, input_example=X.head(5), model_card=card_markdown)

model = mlflow.pyfunc.load_model(info["model_uri"])
labels = model.predict(X_new)
proba = model.predict(X_new, params={"proba": True})
```

`log_to_mlflow` records:

- the tuned hyperparameters as params;
- holdout metrics as `holdout_*`;
- per-fold walk-forward metrics as `wf_*`, with the fold index as the step, plus the mean and standard deviation;
- `validation.json`, which holds the train and holdout periods and the fold boundaries;
- the model card, if given;
- a `pyfunc` model that takes the raw feature frame, with its signature inferred from `input_example`.

Pass `registered_model_name=` to register the model in one step. Only
`mlflow-skinny` is required.

### CLI Tracking

You can also log training runs directly from the CLI with `--mlflow-experiment` and `--mlflow-tracking-uri`:

```bash
autoxgb train data.csv target --mlflow-experiment my-experiment --mlflow-tracking-uri http://localhost:5000
```

This is optional; training runs are not logged to MLflow unless `--mlflow-experiment` is specified. If MLflow is not installed, the command reports a clear error (`uv sync --extra mlflow` or `pip install mlflow-skinny`). Passing `--mlflow-tracking-uri` without `--mlflow-experiment` is rejected.

## ONNX

```python
import onnxruntime as ort
from autoxgb.integrations.onnx import export_onnx, onnx_input

path = export_onnx(trainer, "model.onnx")
sess = ort.InferenceSession(str(path))
labels, proba = sess.run(None, {"input": onnx_input(trainer, X_new)})
```

The ONNX graph contains the XGBoost booster only. `onnx_input` applies the
fitted AutoXGBoost preprocessing (imputation, encoding, scaling) and returns
float32. The test checks that ONNX probabilities match `predict_proba` to 1e-5.
In the notebook run on UCI credit default, the largest difference was 4.2e-7.

## Jupyter notebook

`examples/notebooks/credit_default_walkthrough.ipynb` trains, explains and
documents a credit-default classifier on the UCI *Default of Credit Card
Clients* dataset (CC BY 4.0). It then logs the model to MLflow and exports it
to ONNX. The data is downloaded at runtime by `autoxgb.datasets.fetch_credit_default()`
and cached in `~/.cache/autoxgb`; it is not stored in this repo.

```bash
uv sync --all-extras
uv run --with jupyter jupyter nbconvert --to notebook --execute \
  --output-dir /tmp --output credit_default_run.ipynb \
  examples/notebooks/credit_default_walkthrough.ipynb
```

Or open it in Jupyter or VS Code with the project environment as the kernel.

## Conversational assistant

`ConversationalAssistant()` uses local rules by default. It makes no
model requests, even when provider environment variables are set. To use a
model in Python, install its optional SDK and choose a provider explicitly.

```python
from autoxgb.assistant import ConversationalAssistant

assistant = ConversationalAssistant(
    "openai-compatible",
    base_url="http://localhost:11434/v1",
    model="llama3.2",
)
print(assistant.chat("How do I compare two classifiers?")["message"])
```

| Provider | Install | Settings |
| --- | --- | --- |
| `openai-compatible` | `pip install openai` | Set `base_url` and `model`. Pass `api_key` if the server requires one. |
| `azure-openai` | `pip install openai` | Set `azure_endpoint`, `deployment` and `api_version`. The deployment name selects the model. |
| `gpt4` | `pip install openai` | Set `model` to the OpenAI model ID. |
| `claude` | `pip install anthropic` | Set `model` to the Claude model ID. |
| `bedrock` | `pip install boto3` | Set `model` to a Bedrock model ID that supports Converse. Configure the region and credentials through the AWS SDK. |

For compatible servers such as vLLM, Ollama and LiteLLM, arguments take
precedence over `AUTOXGB_LLM_BASE_URL`, `AUTOXGB_LLM_MODEL` and
`AUTOXGB_LLM_API_KEY`. With no key, this client uses a placeholder for
keyless servers. Azure OpenAI, OpenAI and Claude accept `api_key` or their
SDK's usual environment settings.

Earlier versions constructed a client for `gpt4` and `claude` but answered
locally. Those providers now require a model name and make a request on
each `chat()`. Use `local` to keep answering offline.

### Data sent to the LLM provider

- Each request includes the current message verbatim, including anything
  you paste into it, with the user role and selected model or deployment.
  Claude also receives a 1,024-token output limit.
- AutoXGBoost does not attach earlier messages, dataset names, column names,
  rows, previews, model results or metrics. History, suggested actions and
  the data in the Python response stay local.

## Agent frameworks via MCP

Both examples start `autoxgb mcp` as a stdio subprocess.

```bash
# OpenAI Agents SDK: lists the tools, and runs an agent if OPENAI_API_KEY is set
uv run --with openai-agents python examples/agents/openai_agents_mcp.py

# LangChain: loads the MCP tools as LangChain tools, then profiles, trains and writes a model card
uv sync --extra langchain
uv run python examples/agents/langchain_mcp.py path/to/data.csv target_column [time_column]
```

The LangChain adapter opens a new MCP session for each tool call, so the example
uses `train_model(..., wait_seconds=300)` rather than polling `get_job`.
Models are persisted in the workspace (`$AUTOXGB_HOME`) either way.
