# Market return research

`markets_return_direction` is a research template only. Its predictions are not trading signals.

Use a long panel with a numeric or date-like `timestamp`, a `symbol` and features
known at that timestamp. Keep one row per symbol and period. For a panel with
positive closing prices, build the target before training:

```python
import pandas as pd

from autoxgb.templates import forward_returns
from autoxgb.workspace import Workspace

panel = pd.read_csv("prices.csv")
horizon = 2
panel["return_pct"] = 100 * forward_returns(panel, horizon)
panel.to_csv("labelled.csv", index=False)

ws = Workspace()
record = ws.train(
    "labelled.csv", "return_pct", template="markets_return_direction",
    label_horizon=horizon, n_trials=2,
)
print(record["template_metrics"])
print(ws.model_card(record["model_id"])["markdown"])
```

The helper computes the price ratio minus one over the next `horizon` distinct
panel periods. Missing future observations leave empty targets, which training
drops. For precomputed signed returns, set `label_horizon` to the same period
count. The default is one. Exclude all other future-derived columns from input.

Classification (the default) predicts positive versus non-positive returns and
reports ROC AUC. Pass `task="regression"` to predict the signed size in the
target's units and report RMSE. Both modes use the original signed returns
for the holdout information coefficient (IC). Each period contributes one
Spearman correlation between scores and realised returns. Periods with constant
ranks or one observation are skipped. IC is omitted if no period qualifies.
Hit rate counts matching directions using probability above 0.5 or predicted
return above zero.

The template enforces period splits and purged k-fold tuning. Rows sharing
a timestamp stay together. Training labels overlapping the test window are
purged and the embargo after the test labels is at least the horizon. Tuning
can use later periods. The final holdout uses only earlier training data with
a gap covering the label horizon. See the model card for fold dates and settings.
Leave `entity_column` unset because excluding symbols recurring in the test
window could empty the training set.
