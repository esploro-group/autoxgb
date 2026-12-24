# Reviewing an AutoXGBoost model

Start with the saved model, its Markdown card and a snapshot of the data as
they were available at prediction time. Which observations selected the model?
Which measured performance on new data?

This guide uses the headings of sections IV–VI of
[SR 11-7](https://www.federalreserve.gov/boarddocs/srletters/2011/sr1107a1.pdf)
to organise the software evidence. [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm)
superseded that guidance in April 2026. This guide makes no judgement about
model suitability or regulatory compliance.

## Model development, implementation, and use

- **Inputs.** Check the target, observation time and label horizon.
  [Workspace](../src/autoxgb/workspace.py) can apply a domain template before
  training. A template checks for expected columns, warns about columns it
  flags as sensitive (recorded in `template_validation`), adds domain features
  and names headline metrics (`template_metrics`). It does not set
  hyperparameters or run compliance checks; see the
  [finance templates](../src/autoxgb/templates/finance.py). Check the actual
  features and fitted parameters.
- **Preprocessing.** The [trainer](../src/autoxgb/training/trainer.py) fits
  an [AutoEncoder](../src/autoxgb/preprocessing/encoder.py) on the training
  rows of each split. Review the inferred types, imputation, encoding and
  scaling against the meaning and availability of each input.
- **Selection.** The [Optuna optimiser](../src/autoxgb/training/optimizer.py)
  uses a seeded TPE sampler to search tree depth and count, learning rate,
  sampling fractions and regularisation. Check the objective, trial budget
  and winning parameters. The trainer refits on the final training window.

## Model validation

Read the [card](../src/autoxgb/reporting/model_card.py) alongside the
[trainer's validation summary](../src/autoxgb/training/trainer.py) and
[split definitions](../src/autoxgb/validation/splitter.py).

| Design | What to check |
| --- | --- |
| Random holdout | Tuning normally uses an inner split. If `tuning` is `holdout`, the reported rows also selected the model. Reserve independent evaluation data. |
| User-supplied validation set | The search uses this set for tuning. Evaluate the selected model on separate data. |
| Walk-forward | Each fold tests later rows. Check gaps, repeated timestamps and entity exclusions. Keep the latest holdout separate from selection. |
| Purged k-fold | Purging removes overlapping labels and the embargo excludes additional rows. Training can include later observations. Use the out-of-time holdout to assess forward performance. |

For binary classifiers with probabilities, the [evaluator](../src/autoxgb/validation/evaluator.py)
reports Gini and KS alongside ROC AUC when defined
([#46](https://github.com/esploro-group/autoxgb/issues/46)). These describe
separation. Check probabilities against observed rates separately
([#33](https://github.com/esploro-group/autoxgb/issues/33)).

For binary models trained in the workspace, the model card groups holdout rows
by positive-class probability, highest first. Check the positive label before
interpreting the bad rates. Ties stay together, so you may see fewer than ten
bands. Each band has at least ten rows unless the whole holdout is smaller.
The largest KS at the band boundaries can miss a peak inside a band.

For binary classifiers, accuracy, precision, recall, F1 and the confusion counts
use the 0.5 threshold. The top 1%, 2% and 5% metrics rank the holdout independently.
Tied scores at the cutoff are included, so check the actual fraction flagged.

The fraud template targets a 2% alert rate. It sets the cutoff from predictions
on the final tuning fold, or an inner split of the training data for random
holdouts. Workspace predictions use this fixed cutoff after reload. Compare the
target with the holdout alert rate at that cutoff to check for drift. If there
are no distinct out-of-fold scores, the card explains why predictions keep the
0.5 default.

### Comparing two binary models

Use `autoxgb compare CHAMPION CHALLENGER DATA --target OUTCOME` on a labelled
holdout neither model used for fitting or tuning. The command prints Markdown.
Use `--json` for the same results as `Workspace.compare` and the MCP tool
`compare_models`. The two models must use the same class labels. The second
class is positive. All rows are scored in both runs. Missing or unknown labels
and single-class holdouts are rejected.

For time-ordered fits, the recorded training windows must have the same
start and end. Every comparison time must be strictly later than that end.
The time column is inferred from the models or checked against
`--time-column`. Both manifests must record the window. For two undated
fits the report warns that it cannot check overlap. Confirm that the data
are independent before interpreting the results.

Differences are challenger minus champion. A higher ROC AUC favours the
challenger, as does a lower Brier score. The 95% intervals use the same
observations for both models.

- For independent rows, AUC uses paired DeLong placements with half credit
  for ties. The Brier interval uses the paired differences in squared error.
  Both use normal approximations. An AUC interval needs at least two rows
  of each class.
- For ordered data, the report uses 1,000 paired circular block bootstrap
  draws with a fixed seed. Each block spans the rounded cube root of the
  number of distinct times. All rows at a time stay together. AUC excludes
  single-class draws and reports the number retained. These percentile
  intervals are approximate. Check whether the block length reflects the
  dependence in your data.

At each 1%, 2% and 5% target, the main comparison includes every tie at the
score cutoff. Check the actual count and realised rate next to precision and
recall. When counts differ, a second row compares the same number of alerts
for each model, taking the smaller count of the champion and challenger.
Only this second view breaks ties, in input order. Its precision and recall
can depend on how tied rows are ordered.

For an optional logistic benchmark, supply a separate labelled file with
`--benchmark-train`. Its rows must also precede the holdout. The benchmark
uses the champion's fitted feature transformation and fits the logistic
coefficients on the earlier file. It never fits on the comparison rows.

### Probability calibration

`AutoXGBTrainer`, `AutoXGBClassifier` and `Workspace.train` accept
`calibration="sigmoid"` or `"isotonic"` for binary classification with a
`time_column` and at least two walk-forward folds. The default is `None`.
Use `split_by="period"` to keep equal dates together. Explicit validation sets,
random splits and purged k-fold do not provide the required past-only folds.

Each fold model scores its validation rows using preprocessing fitted on its
training window. The mapping uses these pooled scores and labels, never the
final holdout. Both classes must occur in the pool. Sigmoid fits logistic
regression on the log odds. Isotonic fits a nondecreasing curve and falls
back to sigmoid below 1,000 rows, a [guard against overfitting](https://scikit-learn.org/stable/modules/calibration.html#isotonic).
The card reports the method used and any fallback. A rare outcome may still
have too few positives even in a large pool.

The fold models have less history than the final refit. Compare raw and
calibrated probabilities on the same holdout. Each table groups scores
separately, so ties can change the band sizes. Compare the mean probability
with the observed positive fraction in each band. The Brier score averages
squared probability errors across rows. Calibration can make it worse.

An alert budget uses the last fold on the same probability scale as
`predict_proba`. Isotonic ties can change the observed alert rate. SHAP
explains the booster before calibration. Native save/load and MLflow pyfunc
keep the mapping. ONNX export refuses a calibrated trainer because the graph
only represents the booster.

### Limitations

- **Selection bias.** Choosing the winning trial on the same folds can make
  its tuning mean optimistic. The [selection study](../research/selection-bias/README.md)
  compares this mean with performance on later periods. See
  [#15](https://github.com/esploro-group/autoxgb/issues/15) and
  [the research question](https://github.com/esploro-group/autoxgb/issues/22).
- **Search coverage.** The [backtest overfitting estimate](../src/autoxgb/validation/overfitting.py)
  compares rankings within the recorded walk-forward search. It needs at least
  ten complete trials and six folds. Check the excluded trial count. A missing
  estimate gives no evidence of low risk. Even a low estimate cannot predict
  a change of regime.
- **Short windows.** [Early stopping](../src/autoxgb/training/early_stopping.py)
  uses an inner slice of each training window. A short window or missing
  class can make that slice unusable. That fold uses the tree cap. The final
  count uses the median of usable counts, or the cap if none qualify.
- **Explanations.** [Workspace](../src/autoxgb/workspace.py) computes SHAP
  importance on a sample of held-out rows when available. Check the sample
  and investigate proxies. Feature contributions alone cannot establish
  causation or fairness. [BiasAnalyzer](../src/autoxgb/reporting/bias_analyzer.py)
  needs predictions, outcomes and group data for a separate assessment.

### Reproducing a run

1. Keep the data snapshot, target, feature code, row order, split settings,
   training command and dependency lock. In the matching checkout run
   `uv sync --frozen --all-extras` with its [lock file](../uv.lock).
2. Compare the [fit-time manifest](../src/autoxgb/training/manifest.py)
   ([#70](https://github.com/esploro-group/autoxgb/issues/70)) with the
   [trainer's inputs](../src/autoxgb/training/trainer.py). It records versions,
   platform, UTC time, seed and the working directory's Git commit when available.
   Its fingerprint covers the ordered training schema, features and labels.
   Keep a separate record of holdout rows and uncommitted changes.
3. Keep the model with its [SHA-256 sidecar](../src/autoxgb/_model_files.py)
   ([#71](https://github.com/esploro-group/autoxgb/issues/71)). This digest
   identifies the saved bytes. The training fingerprint and file digest answer
   different questions. Neither reconstructs the input data.
4. Record the [trainer](../src/autoxgb/training/trainer.py) seed (default 42),
   `optuna_jobs` and XGBoost `n_jobs`. For a controlled rerun start with one
   worker each. Parallel trial order can change the [sampler's history](../src/autoxgb/training/optimizer.py).
   The manifest leaves out BLAS configuration and thread scheduling. Compare
   split membership, predictions and metrics with agreed tolerances.

Run `uv run python examples/credit_scoring.py --n-trials 3` and open the
Markdown path printed by [the synthetic example](../examples/credit_scoring.py).
Locate the fold mean, the out-of-time result and the training fingerprint.
This run is below the reporting threshold for the overfitting estimate.

## Model inventory

Use [`autoxgb inventory MODEL_ID --json`](cli-reference.md#autoxgb-inventory-model_id)
to export a [JSON Schema](schemas/inventory.schema.json) record for review.
The following mapping organises evidence for **RBI RAAI 2026, paragraph 107**
and the **RBI MRM 2026 model inventory** as scoped in
[#122](https://github.com/esploro-group/autoxgb/issues/122).
The field names and availability markers are AutoXGBoost conventions.

| Inventory item | Record fields and evidence |
| --- | --- |
| Model and technology | `model_id` identifies the workspace fit. `technology` and `task` identify XGBoost and the fitted task. |
| Development sample and provenance | `training_window`, `training_rows` and `source_sha256` describe the final training sample. The [fingerprint](#reproducing-a-run) covers the ordered schema, features and labels before encoding and excludes the holdout. It differs from a source file checksum. |
| Inputs | `features` lists input columns before template engineering and encoding, excluding the target, time, entity and evaluation-only columns. Path-like or unsupported names appear as null. |
| Validation and uncertainty | `validation.strategy`, `holdout_period` and `metrics` describe the evaluation. `tuning` gives fold count, mean and standard deviation. Standalone holdout `intervals` are unavailable. Paired intervals belong to comparisons. |
| Probability calibration | `calibration` records the fitted method, pooled row count and raw and calibrated holdout Brier scores and reliability bands where available. A null method means no mapping was fitted. |
| Ongoing monitoring | `monitoring` contains development and current row counts, score PSI in trainer order, numeric feature PSI, thresholds and drift status. The maximum PSI determines the descriptive band, low below 0.10, moderate from 0.10 to below 0.25 and high from 0.25. These conventions do not determine approval. |
| Challenger assessment | `challenger_comparisons` gives each challenger ID, row count, model AUC and Brier scores, paired differences, method and 95% intervals when estimable. See [comparison methods](#comparing-two-binary-models). |
| Version history | `version_history` records this fit's ID, creation time, AutoXGBoost and XGBoost versions and Git commit when known. The workspace has no parent version links. |
| Purpose | The institution supplies `intended_use`. |
| Accountability and approval | The institution supplies `accountable_owner` and `approver`. |
| Risk classification | The institution supplies `risk_tier`. |
| Autonomy and oversight | The institution supplies `autonomy` and `human_involvement`. |
| Completeness | `missing` and `requires_institution_input` list the same six institution fields, all exported as null. `unavailable` lists null top-level evidence and validation fields separately. |

The workspace keeps the latest monitoring aggregates and the champion's latest
comparison per challenger. Runs made before these reports were saved cannot
be recovered from the training record. A null monitoring report says nothing
about whether the population has drifted.

### Governed experiments

A model card from a [governed experiment](ai-native.md) also writes an inventory
record. It has the fields above and one more, `governance`: fit and trial counts, the
training data hash, leakage findings, declared column availability, and the
out-of-time holdout with its state and metrics. The field is optional in the
[inventory schema](schemas/inventory.schema.json), because `autoxgb inventory` leaves
it out.

Each line of the experiment's `ledger.jsonl` follows the
[ledger schema](schemas/ledger.schema.json), with one alternative per event. The
schema checks the shape of a line. `ExperimentLedger.verify` checks the hash chain.

## Governance, policies, and controls

The adopting team owns the following work.

- **Conceptual soundness and data suitability.** Document intended use,
  exclusions, representativeness and feature timing. Compare with a simpler
  benchmark or challenger on the same untouched data.
- **Ongoing monitoring.** Set owners, review intervals and escalation criteria.
  [DriftDetector](../src/autoxgb/mlops/drift_detector.py) can compare reference
  and current distributions. A scheduled score and feature stability report
  remains a [separate request](https://github.com/esploro-group/autoxgb/issues/36).
- **Outcomes analysis.** Once labels mature, compare actual outcomes with
  predictions by period and group. Record exceptions, review decisions,
  limits on use and when to retrain or withdraw the model.

The [review discussion](https://github.com/esploro-group/autoxgb/issues/19)
tracks feedback from domain reviewers.
