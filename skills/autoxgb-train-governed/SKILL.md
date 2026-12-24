---
name: autoxgb-train-governed
description: Train a credit, fraud or other tabular risk model with AutoXGBoost as a governed experiment, with walk-forward validation, leakage checks before every fit and a sealed out-of-time holdout. Use when the user asks to build, train, fit, tune or compare an XGBoost or AutoXGBoost model on a CSV or Parquet file, especially time-ordered data such as loan applications or transactions.
---

# Train a governed model with AutoXGBoost

An agent can fit many models quickly and report the best score. AutoXGBoost's governed
experiments count every fit, block leaky columns before the fit and keep the out-of-time (OOT)
holdout sealed. Your job is to stay inside the experiment and report what it records.

## Before you start

- You need two MCP servers from this plugin: `autoxgb-governed` (`start_experiment`,
  `check_leakage`, `fit`, `experiment_report`, `unseal_holdout`, `model_card`) and `autoxgb`
  (`profile_dataset`, `list_domain_templates`, `get_model`, `explain_model`, ...). If the tools
  are missing, run `autoxgb --version`. If that fails, tell the user to install AutoXGBoost with
  `uv tool install git+https://github.com/esploro-group/autoxgb` and stop. Do not train with
  your own XGBoost script as a substitute.
- Do not use `train_model` on the `autoxgb` server for a model someone will rely on. It is not
  counted in any experiment and has no sealed holdout.
- Paths are read by the server. Relative paths resolve against the project directory. If a
  read is refused, the server's `AUTOXGB_ALLOWED_DIRS` allowlist may exclude the folder.

## Workflow

1. **Profile.** Call `profile_dataset(path, target)`. Note rows, class balance, missingness and
   `likely_time_columns`. For loans or transactions, a time column is almost always needed:
   without one, validation is a random split that leaks the future.
2. **Pick the holdout before any fit.** Choose `holdout_start` (ISO date) so that about the
   last 20 to 25 per cent of the time range is held out. Name identifier columns (`loan_id`,
   `customer_id`) as `id_columns`. For repeated entities, declare the ID as `entity_column`
   to measure distinct nonmissing OOT ID overlap. Use `entity_disjoint=true` when the
   intended use requires unseen entities. Tell the user the window you chose and why.
3. **Start the experiment.** `start_experiment` with the chosen named arguments. Keep the
   `experiment_id`. Rows on or after `holdout_start` are sealed through any declared
   `holdout_end` (inclusive).
4. **Check leakage.** For binary group comparisons, pass the same `evaluation_only_columns`
   to `check_leakage` and `fit`. Keep them out of `drop_columns`. Findings on these columns
   are warnings. Only the selected model gets a group table, after the out-of-time unseal.
   Call `check_leakage(experiment_id)`. For each finding read `code`, `column`,
   `evidence` and `suggested_action`. Errors block the fit. For feature errors, drop the
   column, or put it in `acknowledged` as `{column: reason}` only after you have checked,
   and can say, why it is known at decision time. For strict entity overlap, use an
   entity-disjoint holdout in a new experiment; dropping or acknowledging the ID cannot
   resolve it. Report warnings (`entity_overlap`, `time_proxy`, `outcome_name`, a `missingness_proxy`
   below the error threshold) to the user; do not silently drop or keep them.
5. **Fit on development rows.** `fit(experiment_id, n_trials, drop_columns, n_splits, gap,
   metric)`. With a time column this is expanding-window walk-forward tuning. Set `gap` to the
   label horizon in rows when labels overlap (for example a 12-month default flag). `fit` is
   synchronous: start with `n_trials` 5 to 10. If the result is `ok: false`, act on
   `error.code` and `error.next_actions` (for feature leakage, `details.columns_to_drop`).
   For `FIT_FAILED`, read `error.message` for the reason and `error.details.fit` for the fit
   number. The attempt was counted. Check `experiment_report` against the agreed budget before
   retrying. `monotone_constraints` work only on numeric columns that are not encoded as
   categories. Low-cardinality integer columns may be encoded as categories.
6. **Iterate with a budget.** Agree on a small number of fits (about 3 to 5), each changing one
   thing for a stated reason. Every fit and trial is counted; never start a new experiment to
   reset the count.
7. **Compare on development metrics only.** Call `experiment_report(experiment_id)`. Choose
   on `metrics.walk_forward_mean` and the development validation metrics. Before the unseal, do
   not call `predict`, `compare_models` or `check_stability` on rows at or after
   `holdout_start`: the `autoxgb` server does not enforce the seal yet (issue #129).
8. **Unseal once.** `unseal_holdout(experiment_id, model_id, reason)` for the one model you
   would put forward, with the reason you chose it. It is irreversible. If the user wants to
   keep iterating, leave it sealed and say so.
9. **Document.** Follow the `autoxgb-model-card` skill.

## Report

Quote numbers only from tool output, with the tool that produced them. Never round up, never
estimate a metric you did not get from a tool, and never quote a score without the counts.

```text
Data:        <file>, <rows> rows, target <target>, time column <col>, <first> to <last>
Holdout:     from <holdout_start>, <rows> rows, <sealed | unsealed for model_id>
Experiment:  <experiment_id>, ledger <ledger_path>, ledger_intact <true|false>
Search:      <fits> fits (<fit_attempts> attempts, <blocked> blocked), <trials> trials
Leakage:     dropped <columns and codes>; acknowledged <column: reason>; warnings <...>
Chosen:      fit #<n> <model_id>: walk-forward mean <metric> <value> (development rows)
OOT:         <metrics from unseal_holdout>, or "still sealed"
Caveats:     <leakage heuristics only, no fairness check run, small sample, ...>
```

Outputs are estimates on held-out data, not credit decisions or advice.

## More

- The governed loop, error codes and what the leakage checks cannot catch:
  https://github.com/esploro-group/autoxgb/blob/main/docs/ai-native.md
- Walk-forward validation, gap and embargo:
  https://github.com/esploro-group/autoxgb/blob/main/docs/time-series-validation.md
