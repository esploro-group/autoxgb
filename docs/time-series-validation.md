# Walk-forward validation

Financial data is time-ordered. A random train/test split lets the model learn
from rows that come after the rows it is scored on. On market, credit and fraud
data that leakage can inflate scores. With a time column, AutoXGBoost uses
past-only walk-forward tuning by default and reserves the most recent data
for a final evaluation.

## What happens with `time_column`

```python
trainer = AutoXGBTrainer(time_column="date", n_splits=5, gap=1, metric="roc_auc", n_trials=30)
trainer.fit(X, y, test_size=0.2)   # X contains "date"
```

1. **Sort.** Rows are stably sorted by `time_column`, and the column is then
   dropped from the features.
2. **Out-of-time holdout.** The most recent `test_size` fraction of rows is
   set aside. It is never used for tuning. The `gap` rows just before it are
   dropped, so labels that look forward (such as "next week's sign") cannot
   overlap the holdout.
3. **Expanding-window folds.** The remaining rows are split into `n_splits`
   folds by `TimeSeriesSplitter`. Each fold trains on every row before its test
   window, minus `gap` embargoed rows. Fold *k*'s test window always starts
   after its training window ends.
4. **Per-fold preprocessing.** Imputation, encoding and scaling are refitted
   on each fold's training rows only.
5. **Tuning.** Optuna maximises the mean fold score (scores are negated for
   loss metrics).
6. **Final fit and report.** The best parameters are refitted on all
   pre-holdout rows and scored once on the holdout. The results are available
   in three places:
   - `trainer.walk_forward_results`: per-fold metrics for the chosen parameters, plus their mean and sd;
   - `trainer.validation_info`: train and holdout periods, fold boundaries and a one-line description;
   - `trainer.training_metrics`: holdout metrics.

The same path is used by the CLI (`--time-column`), the sklearn wrappers
(`time_column=`), the MCP `train_model` tool and Studio's *Time column*
field. The model card records the strategy.

Without a time column, AutoXGBoost uses a random holdout (stratified for
classification). Optuna tunes on an inner 20% split of the remaining training
rows, so the holdout is scored once, by the final model. It says so in its
output, so you can tell which scheme produced a number. (With fewer than 20
training rows there is no inner split; the description then warns that the
holdout metrics are optimistic.)

## What the row-based fold guarantee covers

When using `TimeSeriesSplitter` directly in row mode, sort the input yourself.
The [Lean proof](../lean/README.md) establishes that training positions precede
test positions by the requested integer gap in the **modelled split arithmetic**.
It does not verify the Python implementation; CI compares Python and Lean on a
grid of inputs. It does not rule out equal timestamps across a row boundary or
leakage inside features. Period splits, duration gaps and `PurgedKFold` are
outside its scope.

## Multiple rows per timestamp

By default a cut can fall inside a date. When several accounts share the same
timestamp, ask the trainer to keep all rows for each timestamp together.

```python
trainer = AutoXGBTrainer(time_column="date", split_by="period", n_splits=3, gap=2)
trainer.fit(X, y, test_size=0.2)
```

The holdout takes the most recent 20% of distinct timestamps, rounded to
the nearest whole timestamp with a minimum of one. It can contain more or
less than 20% of the rows. Each fold and the holdout leave two complete
observed timestamps out of training immediately before the test window.
Missing calendar days do not count. Distinct times on the same day stay
distinct, so use a date column for daily splits. An account can still appear
in different periods.

The same option is available as `--split-by period` on `autoxgb train`, or
`split_by="period"` on the sklearn estimators, `Workspace.train` and the MCP
`train_model` tool. In Studio, choose a **Time column**, select **Distinct
timestamps** under **Split by**, then set **Gap** in observed timestamps.
The model card shows the split unit and the dates of the holdout and each
tuning fold.

For pre-sorted data, use `TimeSeriesSplitter(split_by="period")` and pass
one timestamp per row as `groups` to `split`. Its integer `test_size` is
the number of distinct timestamps per fold.

## Evaluating accounts unseen in each window

Pass `entity_column="account_id"` alongside `time_column` to measure performance
on accounts absent from the corresponding training set. The CLI option is
`--entity-column`. Studio exposes **Entity ID** after you select a time column.

In both row and period mode, the split boundaries and gap are calculated first.
For each fold, every training row whose ID occurs in that fold's test window is
then removed before fitting the encoder and model. The final fit uses the same
rule against the holdout. All test rows stay in place. An account excluded in
one window can be used for training in another.

The ID column must be present and complete. It is never a feature. If all
training accounts return in a test window, training stops and names that
window. The model card and `validation_info` report the number of training rows
and distinct IDs removed per fold and for the holdout (`holdout_exclusions`).

## Choosing `gap`

For a label measured in elapsed time, set `gap="1D"` or another positive
duration understood by `pandas.Timedelta`. This requires a `time_column`
with valid dates or datetimes, in either split mode. For example, if a test
starts on Monday 12 January, a one-day gap keeps Friday 9 January. A gap of
one observed business date drops Friday. If the test starts on Tuesday,
Monday is exactly on the one-day cutoff and is excluded.

Only rows with `time < test_start - duration` are eligible for training.
Trim the holdout's training data first. On that prefix, size the folds as
for `gap=0`, then trim each training window without moving its test rows.
Entity exclusion runs afterwards. An empty training window raises an error.

Use `--gap 1D` on the CLI or choose **Elapsed time** under **Gap unit** in
Studio. With `TimeSeriesSplitter`, supply sorted timestamps in `groups` even
in row mode.

For an integer, set `gap` to at least the label horizon, measured in rows by default or
observed timestamps in period mode. For a label built from the next 5 rows,
use `gap=5` in row mode. If features use trailing windows that could
straddle the boundary, a larger gap is safer.

## Purged k-fold for overlapping labels

Keep the default `cv="walk_forward"` to simulate predicting each test block
from its past. Choose `cv="purged_kfold"` to test every eligible pre-holdout
observation once, including the earliest block. **Tuning can train on rows
after the test window.** Use the separate out-of-time holdout to assess
performance on later data.

```python
trainer = AutoXGBTrainer(
    time_column="date", cv="purged_kfold", n_splits=4,
    label_horizon=2, embargo=1, split_by="period",
)
trainer.fit(X, y, test_size=0.2)
```

The same options work in `AutoXGBClassifier`, `AutoXGBRegressor`,
`Workspace.train` and the MCP `train_model` tool. In Studio, choose a time
column on the Training page, set **Split by** to **Distinct timestamps**
and select **Purged k-fold**. Set **Label horizon** to 2 and **Embargo**
to 1 to match the exclusion windows above.

On the CLI use
`--cv purged_kfold --label-horizon 2 --embargo 1 --split-by period`
with `--time-column date`. For pre-sorted data, import `PurgedKFold` from
`autoxgb.validation` and pass timestamps as `groups` for period splits.

Both counts are non-negative integers, measured in rows by default or in
distinct observed timestamps with `split_by="period"`. Each label covers
the closed interval `[t, t + label_horizon]`. For test units 5 through 9
and the settings above:

1. Units 3 and 4 have labels that reach the test block. The last test label
   ends at 11, so units 10 and 11 overlap it too. Purge all four.
2. The embargo starts **after** the last label ends. Skip unit 12 and
   resume training at 13. This is one unit more conservative than counting
   the embargo from the last label end, which would resume at 12.
3. Apply any `entity_column` exclusion to the remaining training rows.
   The model card and `validation_info["folds"]` report the actual row
   counts for each removal, even when periods contain different row counts.

The final holdout keeps its original test dates. Before tuning and final
fitting, remove enough preceding rows to satisfy both `gap` and the label
horizon. Within tuning folds the horizon and embargo govern exclusions.
An empty training set raises an error naming the fold. The existing
`walk_forward_results` attribute holds the tuning scores for either scheme.

See Marcos López de Prado, *Advances in Financial Machine Learning* (Wiley,
2018), [chapter 7](https://www.oreilly.com/library/view/advances-in-financial/9781119482086/c07.xhtml),
and the [boundary convention for this implementation](https://github.com/esploro-group/autoxgb/issues/32#issuecomment-7735654192).

## Tuning controls

Each Optuna trial normally fits a model on every usable fold. With
`pruning=True`, the trainer reports the running mean of the finite tuning
scores after each scored fold. Losses are negated so higher is always better.
Optuna's median pruner waits for five completed trials and at least half
the folds (rounded up) before it can stop a trial. Only completed trials
can win. The chosen parameters are still evaluated on all usable folds and
the final fit uses the full training window.

```sh
autoxgb train panel.csv target --time-column date --n-splits 5 --n-trials 50 \
    --pruning --n-jobs 2 --device cpu --optuna-jobs 1
```

Pruning requires a time column and at least two folds. It cannot be used
with a separate validation set. Early walk-forward folds have less training
history and noisier scores. A trial that would do well later can be dropped
early, so compare against an unpruned run. The holdout never enters the pruning
decision. With pruning enabled, the CLI, model card and
`trainer.validation_summary()["pruned_trials"]` report how many trials stopped.

The trainer, scikit-learn estimators, workspace and MCP `train_model` accept
the same options as Python keywords. The CLI uses hyphens in their names.

- `pruning` defaults to false. It stops a trial between folds, without
  changing the number of trees within a fit.
- `early_stopping_rounds` sets patience within each walk-forward fold.
  It is off by default. See [early stopping](#early-stopping-within-folds).
- `n_jobs` sets threads per XGBoost fit. Omitting it keeps XGBoost's default.
- `optuna_jobs` sets concurrent trials (default 1). Running several multithreaded
  fits at once can oversubscribe the CPU. Use one thread per fit when running
  many trials in parallel. Keep trials sequential for reproducible sampling.
- `device` accepts `cpu` or `cuda`. Omitting it keeps XGBoost's default.
  Explicit CUDA requests fail before tuning if XGBoost falls back to the CPU.

For a timing comparison, run
`OMP_NUM_THREADS=1 uv run python scripts/benchmark_tuning.py --n-trials 10 50`.
The script downloads [UCI credit default](https://archive.ics.uci.edu/dataset/350)
(Yeh, 2009, CC BY 4.0) at runtime. The rows have no individual timestamps.
Both modes use the same seeded shuffle and a synthetic ordering column that is
excluded from the features. The script times `fit` and reports the best
five-fold tuning ROC AUC and the ROC AUC on the last 20% of that shuffle.
This measures tuning cost and score changes on a fixed split. It cannot
estimate performance on future periods.

### Early stopping within folds

Set `early_stopping_rounds=10` (CLI: `--early-stopping-rounds 10`) to stop
after ten rounds without improvement in XGBoost's validation loss (log loss
for classification, RMSE for regression). This needs a time column, at least
two walk-forward folds and no separate validation set.

Each trial uses its `n_estimators` as a cap. The last 20% of each training
window, rounded to the nearest row or distinct timestamp according to
`split_by`, selects the tree count. The inner training slice respects the
same gap and entity exclusions and has its own preprocessor. The trainer then
refits on the whole training window before scoring the outer test rows.
Neither those test rows nor the holdout select the tree count. This extra fit
can cost more on small datasets. Optuna pruning still sees one score per
scored fold, with the same warm-up.

`trainer.validation_summary()["folds"]` records each zero-based `best_iteration`
and its tree count (`best_iteration + 1`). If fewer than five units remain,
the gap or exclusions leave no training rows, a timestamp would span both
slices, or a classification split lacks classes, the fold uses the cap and
records `early_stopping_fallback`. The final fit uses the median of the winning
trial's valid tree counts (half counts round up), or the cap if none qualify.
The model card shows that choice and any fallbacks.

## Backtest overfitting

After a walk-forward fit, `trainer.validation_summary()["trial_scores"]` has
one row per Optuna trial. Each row records `trial_id`, `state` (`complete` or
`pruned`) and `scores`. Column `i` corresponds to `summary["folds"][i]`, including
its training and test dates. The scores are the individual objectives Optuna
maximises, so errors such as MAE are negated. `tuning_mean` is the winning
mean in the original units of `tuning_metric`. Skipped, non-finite and
unreached scores are `None`. The summary survives saving and loading the model.

```python
from autoxgb.validation.overfitting import backtest_overfitting

summary = trainer.validation_summary()
estimate = backtest_overfitting(summary["trial_scores"])  # also stored in summary["pbo"]
```

The probability of backtest overfitting (PBO) estimates how often picking
the best trial on half the tuning blocks gives a below-median result on the
other half. It uses [combinatorially symmetric cross-validation](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)
on the recorded scores. It never refits a model or uses the final holdout.
The estimate describes selection within this search. It cannot predict a
change of regime or replace evaluation on later data.

- Require at least **10 complete trials and 6 folds**. Fewer trials give
  coarse ranks and six blocks already give only 20 half-splits. Below either
  threshold, `probability` is `None` and the card omits the estimate.
- Exclude pruned trials and rows missing any score so every comparison uses
  the same windows. Pruning preferentially removes weak early performers.
  The card shows how many trials were excluded because the surviving trials
  may be unrepresentative.
- Use one block per fold for even counts up to 12. Otherwise use the largest
  even count up to 12 that fits, averaging adjacent folds into blocks as
  evenly as possible, longer blocks first. Seven folds therefore start with
  one pair followed by five single folds. Each block gets equal weight.
  This keeps every fold and bounds the calculation at 924 half-splits.
- Try every half of the blocks, including both directions of each split.
  Average the results for tied winners. Count a tie at the median as half.

## Reading the results honestly

`examples/walk_forward_rates.py` builds a weekly panel from three public FRED
Treasury series. The label is the sign of next week's change in the 10-year
yield. Here is one run (1,914 weeks; 15 trials; gap 1; ROC AUC; seed 42):

| | ROC AUC |
| --- | --- |
| Walk-forward folds | 0.5805, 0.5009, 0.5161, 0.5261, 0.5839 (mean 0.5415 ± 0.0342) |
| Out-of-time holdout, 2019-08-09 → 2026-12-04 (383 weeks) | 0.5028 |

The holdout is at chance. The folds look slightly better, but the fold mean is
what Optuna maximised when it picked the hyperparameters, so it is biased upward. The holdout is the
number to believe. This is the expected outcome for weekly rate direction, and
it is exactly what the validation is meant to reveal.

## Limitations

- Walk-forward handles one time-ordered sequence. For panels of many entities
  (loans, cards), it splits on the time column across all entities. It does not
  group by entity.
- The holdout is a single period. Look at the fold spread before trusting any
  single number.
- Features are your responsibility. AutoXGBoost cannot detect a feature that
  was computed with future information before it reached the trainer.
