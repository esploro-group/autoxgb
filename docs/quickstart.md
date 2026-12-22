# Quickstart

Every command on this page was run against this repository. The numbers come
from those runs, on the dataset named. With the same seed, your numbers should
be close but may not match exactly across platforms and library versions.

## Install

AutoXGBoost will be published on PyPI as `autoxgboost` (the name `autoxgb`
there belongs to an unrelated project; do not install both, see the README).
It is **not published yet**, so `pip install autoxgboost` will not work until
the first release. Install from source:

```bash
git clone https://github.com/esploro-group/autoxgb.git
cd autoxgb
uv sync                      # core; add --all-extras for MLflow, ONNX, LangChain, notebook
uv run autoxgb --version
```

or into an existing environment:

```bash
pip install "autoxgboost @ git+https://github.com/esploro-group/autoxgb.git"
```

The import package and the command are `autoxgb`.

Python 3.12 or later is required. On a busy shared machine, set `OMP_NUM_THREADS`
to a small number. XGBoost's OpenMP threads can otherwise contend badly.

## 1. Train from the CLI

Fetch a public credit-default dataset: the UCI *Default of Credit Card
Clients* set (30,000 rows, CC BY 4.0). Then train on it:

```bash
uv run python -c "from autoxgb.datasets import fetch_credit_default; fetch_credit_default().to_csv('credit.csv', index=False)"
uv run autoxgb train credit.csv default --n-trials 10 --metric roc_auc
uv run autoxgb explain autoxgb_output/model.pkl credit.csv --n-samples 200
```

With all 23 features and 10 trials, one run (library versions from
`uv.lock`) gave ROC AUC 0.7717, accuracy 0.8178 and log loss 0.4347 on a random
stratified 20% holdout. A fresh `pip install` with newer libraries gave 0.7777. Optuna tuned on
an inner 20% split of the training rows, so the holdout was scored only once,
by the final model. `explain` writes SHAP plots and `feature_importance.csv`
to `explanations/`.

## 2. Python API

```python
from autoxgb import AutoXGBTrainer
from autoxgb.datasets import fetch_credit_default

df = fetch_credit_default()                     # downloaded and cached on first use
X, y = df.drop(columns=["default", "sex", "marriage"]), df["default"]

trainer = AutoXGBTrainer(task="classification", n_trials=10, metric="roc_auc", random_seed=42)
trainer.fit(X, y, test_size=0.2)

print(trainer.validation_info["description"])   # Random stratified holdout (20%); hyperparameters tuned on ...
print({k: round(trainer.training_metrics[k], 4) for k in ("roc_auc", "accuracy", "log_loss")})
proba = trainer.predict_proba(X.head())[:, 1]
trainer.save("credit_model.pkl")                # AutoXGBTrainer.load("credit_model.pkl")
```

Output from one run: `{'roc_auc': 0.777, 'accuracy': 0.8183, 'log_loss': 0.4303}`.

The scikit-learn style equivalent is `autoxgb.sklearn.AutoXGBClassifier`. See
[integrations.md](integrations.md).

### Save a tabular model without pickle

For uncalibrated classification or regression, use the same fitted trainer
and select the native format explicitly in both calls.

```python
trainer.save("credit_model.ubj", format="native")
restored = AutoXGBTrainer.load("credit_model.ubj", format="native")
assert (restored.predict_proba(X.head())[:, 1] == proba).all()
```

Copy the XGBoost UBJSON file, its `.json` companion, `.sha256` and any
`.sig` together. The version 1 JSON records the fitted preprocessing
rules, feature order, class labels and training metadata, including the
manifest. Keep any separately generated model card with the files.
Undefined reporting metrics are recorded as JSON `null`. Treat the JSON
as sensitive because it may contain category names and fitted statistics.

The trainer records the last successful save or load in `saved_format_`.
Pass `model_format=restored.saved_format_` to `ModelCardGenerator` to
record it on a card. Workspace and Studio cards include it when known.
The training manifest stays unchanged.

The native loader rejects a missing or mismatched companion, an unsupported
version or a different encoded feature order. It never tries pickle.
Omitting `format` selects pickle regardless of the filename. Use the default
for existing trusted pickle files. Native version 1 does not support calibrated
models, temporal forecasters, custom transformers or non-JSON category values.
Use string column names and finite fitted preprocessing statistics.
Only load files from trusted sources. See [model checks](../SECURITY.md#checking-a-saved-model).

## 3. Time-ordered data: walk-forward

```bash
uv run python examples/walk_forward_rates.py --csv-out rates_weekly.csv
uv run autoxgb train rates_weekly.csv next_week_sign --time-column date \
  --n-splits 5 --gap 1 --metric roc_auc --n-trials 15 --output ./rates_model
```

![CLI walk-forward output](assets/screenshots/cli-walk-forward.png)

The label is the sign of next week's change in the US 10-year Treasury yield
(FRED data). The out-of-time holdout ROC AUC was 0.5028, which is chance. That
is the honest answer for this target. See
[time-series-validation.md](time-series-validation.md).

## 4. Finance templates

```bash
uv run python examples/credit_scoring.py     # finance_credit_scoring, out-of-time on application date
uv run python examples/fraud_detection.py    # finance_fraud_detection, walk-forward on transaction time
```

Both generate synthetic data, so they run offline. Each takes under a minute
with the default 10 trials. They train through `autoxgb.workspace.Workspace`
(the API behind the MCP server), then print the validation scheme,
walk-forward and holdout metrics, top SHAP features, and the path of the model
card. The credit example also prints per-applicant reason codes; the fraud
example prints precision and recall at several alert budgets.

## 5. Give it to an agent (MCP)

```bash
claude mcp add autoxgb -- uvx --from git+https://github.com/esploro-group/autoxgb autoxgb mcp
```

Then ask Claude to *"profile ~/data/loans.csv with target default, then train
with time_column issue_date"*. For other clients, see [mcp.md](mcp.md).

## 6. Studio UI

```bash
uv run autoxgb serve --port 8000
cd studio-ui/dashboard && npm ci && npm run dev    # http://localhost:3000
```

See [studio-guide.md](studio-guide.md).
