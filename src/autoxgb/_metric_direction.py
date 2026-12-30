"""Shared metric metadata with no package imports, so any module can use it."""

# Metrics where a lower value means better performance.
LOWER_IS_BETTER_METRICS = frozenset({"mae", "mse", "rmse", "mape", "log_loss"})
