# How much does tuning add to the walk-forward score?

With **independent credit labels**, five inner folds and 30 trials, the selected
mean ROC AUC was **0.5096**, compared with 0.4991 for one trial.
The population value is 0.5. The mean on later data was 0.5044.
This control isolates the effect of choosing among noisy scores.

The table reports **winning inner mean minus later ROC AUC**. Each entry
averages four disjoint outer windows and five seed pairs. Positive values mean
the tuning score was higher. The interval covers the middle 80% of the 20
observed gaps at 30 trials. Windows share training history and seeds reuse
dates, so this describes variation without assuming independent samples.

| Data | Folds | 1 trial | 10 trials | 30 trials | 30-trial p10 to p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rates | 3 | -0.0256 | -0.0110 | +0.0050 | -0.0578 to +0.0634 |
| Rates | 5 | -0.0268 | -0.0089 | -0.0148 | -0.0513 to +0.0179 |
| Credit | 3 | -0.0093 | -0.0084 | -0.0086 | -0.0480 to +0.0434 |
| Credit | 5 | -0.0096 | -0.0090 | -0.0073 | -0.0481 to +0.0456 |
| Null | 3 | -0.0063 | +0.0027 | +0.0057 | -0.0120 to +0.0219 |
| Null | 5 | -0.0064 | +0.0043 | +0.0052 | -0.0134 to +0.0247 |

The one-trial reference has no search among candidates. Even then, changes
over time, sample size and the final refit can move the gap. The
[notebook](selection_bias.ipynb) compares matched runs and checks how well
the average of earlier outer scores predicts the next score. For five folds
and 30 trials, using this average in place of the tuning mean reduced mean
absolute error from 0.0180 to 0.0168 on the null data, but raised it from
0.0303 to 0.0427 on rates. Only three periods per seed have prior scores.
Keep the tuning mean labelled separately from later-period performance.

## Reproduce

From the repository root, run `uv sync --all-extras` and open the notebook
with that Python environment. Run all cells to analyse [scores.csv](scores.csv)
offline. It contains one row per fitted search, with no individual records.
To refit, set `RECOMPUTE=1` before starting the kernel. This runs 360 searches
and requires the [FRED](https://fred.stlouisfed.org/) series or their
`AUTOXGB_CACHE` copy. The notebook checks the dated frame's SHA-256 before
training. It never overwrites the saved scores.

The reference run used Python 3.13, XGBoost 3.1.2, Optuna 4.6.0,
scikit-learn 1.7.2, pandas 2.3.3 and NumPy 2.3.5. Each search used one
XGBoost thread and sequential trials. See [#22](https://github.com/esploro-group/autoxgb/issues/22)
for the research question.
