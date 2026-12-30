"""
Comprehensive examples of temporal forecasting with AutoXGBoost Stage 5.

This demonstrates:
1. Basic forecasting workflow
2. Using AutoXGBTrainer.fit_temporal()
3. Direct use of TemporalForecaster
4. Walk-forward validation
5. Seasonality detection
6. Holiday features
"""

import numpy as np
import pandas as pd

# Example 1: Simple Sales Forecasting with AutoXGBTrainer
print("=" * 80)
print("Example 1: Simple Sales Forecasting with AutoXGBTrainer")
print("=" * 80)

# Generate synthetic sales data with trend and weekly seasonality
dates = pd.date_range(start="2023-01-01", periods=365, freq="D")
trend = np.linspace(100, 150, 365)
seasonal = 20 * np.sin(2 * np.pi * np.arange(365) / 7)  # Weekly pattern
noise = np.random.normal(0, 5, 365)
sales = trend + seasonal + noise

sales_data = pd.DataFrame({"date": dates, "sales": sales})

print(f"\nDataset: {len(sales_data)} days of sales data")
print(sales_data.head())

# Train forecaster using AutoXGBTrainer
from autoxgb import AutoXGBTrainer

trainer = AutoXGBTrainer(task="forecasting")
trainer.fit_temporal(
    data=sales_data, timestamp_col="date", target_col="sales", horizon=30, frequency="D"
)

# Generate 30-day forecast with prediction intervals
forecast = trainer.predict_temporal(steps=30, return_intervals=True)

print("\n30-day forecast generated")
print(f"Point forecast: {forecast['point_forecast'][:5]}...")
print(f"Lower bound: {forecast['lower_bound'][:5]}...")
print(f"Upper bound: {forecast['upper_bound'][:5]}...")


# Example 2: Direct use of TemporalForecaster
print("\n" + "=" * 80)
print("Example 2: Direct use of TemporalForecaster")
print("=" * 80)

from autoxgb import TemporalForecaster

forecaster = TemporalForecaster(
    horizon=7, frequency="D", quantiles=[0.025, 0.975]  # 95% prediction intervals
)

forecaster.fit(data=sales_data, timestamp_col="date", target_col="sales")

# Get feature importance
importance = forecaster.get_feature_importance()
print("\nTop 10 most important features:")
print(importance.head(10))


# Example 3: Forecasting with Exogenous Variables
print("\n" + "=" * 80)
print("Example 3: Forecasting with Exogenous Variables (Marketing Impact)")
print("=" * 80)

# Add marketing spend as exogenous variable
sales_data_with_marketing = sales_data.copy()
sales_data_with_marketing["marketing_spend"] = np.random.uniform(1000, 5000, 365)
sales_data_with_marketing["is_promo"] = (np.random.random(365) > 0.8).astype(int)

# Impact marketing on sales
sales_data_with_marketing["sales"] += (
    sales_data_with_marketing["marketing_spend"] / 100 + sales_data_with_marketing["is_promo"] * 30
)

forecaster_exog = TemporalForecaster(horizon=14, frequency="D", use_exog=True)

forecaster_exog.fit(
    data=sales_data_with_marketing,
    timestamp_col="date",
    target_col="sales",
    exog_cols=["marketing_spend", "is_promo"],
)

print("\nForecaster fitted with exogenous variables")
print("Exogenous features: marketing_spend, is_promo")


# Example 4: Seasonality Detection
print("\n" + "=" * 80)
print("Example 4: Detecting Seasonality Patterns")
print("=" * 80)

from autoxgb import SeasonalityDetector

detector = SeasonalityDetector()
result = detector.detect(sales_data["sales"].values)

print(f"\nSeasonality detected: {result['has_seasonality']}")
print(f"Dominant period: {result['dominant_period']} days")
print(f"Seasonality strength: {result['strength']:.3f}")
print(f"Type: {result['seasonality_type']}")


# Example 5: Holiday Features
print("\n" + "=" * 80)
print("Example 5: Using Holiday Features")
print("=" * 80)

from autoxgb import HolidayCalendar

# US holidays
holiday_cal = HolidayCalendar(country="US")
holiday_cal.add_custom_event("Black Friday", ["2023-11-24"])

# Generate holiday features
holiday_features = holiday_cal.generate_features(sales_data["date"])

print("\nHoliday features generated:")
print(holiday_features.columns.tolist())
print(f"\nNumber of holidays in dataset: {holiday_features['is_holiday'].sum()}")

# Combine with sales data
sales_with_holidays = pd.concat([sales_data, holiday_features], axis=1)
print(f"\nDataset shape with holidays: {sales_with_holidays.shape}")


# Example 6: Walk-Forward Validation
print("\n" + "=" * 80)
print("Example 6: Walk-Forward Validation")
print("=" * 80)

from autoxgb import WalkForwardValidator
from sklearn.linear_model import LinearRegression

validator = WalkForwardValidator(
    initial_train_size=300,  # Use 300 days for initial training
    horizon=7,  # Forecast 7 days ahead
    step_size=7,  # Move forward 1 week each time
)

# Prepare data
sales_with_features = sales_data.copy()
# Add simple features
sales_with_features["day_of_week"] = pd.to_datetime(sales_with_features["date"]).dt.dayofweek
sales_with_features["month"] = pd.to_datetime(sales_with_features["date"]).dt.month

# Run validation
model = LinearRegression()
results = validator.validate(
    data=sales_with_features, target_col="sales", model=model, feature_cols=["day_of_week", "month"]
)

print("\nWalk-forward validation completed")
print(f"Number of folds: {results['n_folds']}")
print("\nOverall metrics:")
for metric, value in results["overall_metrics"].items():
    if not metric.endswith("_mean") and not metric.endswith("_std"):
        if metric == "mape":
            print(f"  {metric}: {value:.2%}")
        elif metric == "smape":
            print(f"  {metric}: {value:.2f}%")
        else:
            print(f"  {metric}: {value:.3f}")


# Example 7: Automatic Lag Selection
print("\n" + "=" * 80)
print("Example 7: Automatic Lag Selection with ACF/PACF")
print("=" * 80)

from autoxgb import AutoLagSelector

lag_selector = AutoLagSelector(max_lags=30, method="auto")
lag_selector.fit(sales_data["sales"].values)

print(f"\nAutomatically selected lags: {lag_selector.selected_lags_}")
print(f"Number of lags selected: {len(lag_selector.selected_lags_)}")


# Example 8: Time-Series Decomposition
print("\n" + "=" * 80)
print("Example 8: Time-Series Decomposition (Trend + Seasonal + Residual)")
print("=" * 80)

from autoxgb import TimeSeriesDecomposer

decomposer = TimeSeriesDecomposer(period=7, method="STL")
components = decomposer.decompose(sales_data["sales"].values)

print("\nDecomposition results:")
print(f"  Trend: {components['trend'][:5]}...")
print(f"  Seasonal: {components['seasonal'][:5]}...")
print(f"  Residual: {components['residual'][:5]}...")

trend_strength = decomposer.get_trend_strength(sales_data["sales"].values)
seasonal_strength = decomposer.get_seasonal_strength(sales_data["sales"].values)

print(f"\nTrend strength: {trend_strength:.3f}")
print(f"Seasonal strength: {seasonal_strength:.3f}")


# Example 9: Temporal Metrics
print("\n" + "=" * 80)
print("Example 9: Specialized Temporal Metrics")
print("=" * 80)

from autoxgb import TemporalMetrics

# Generate some predictions
y_true = sales_data["sales"].iloc[-30:].values
y_pred = y_true + np.random.normal(0, 5, 30)
y_train = sales_data["sales"].iloc[:-30].values

metrics_calc = TemporalMetrics()
metrics = metrics_calc.calculate_all(y_true=y_true, y_pred=y_pred, y_train=y_train)

print("\nTemporal forecast metrics:")
print(f"  MAE: {metrics['mae']:.3f}")
print(f"  RMSE: {metrics['rmse']:.3f}")
print(f"  MAPE: {metrics['mape']:.2%}")
print(f"  SMAPE: {metrics['smape']:.2f}%")
print(f"  MASE: {metrics['mase']:.3f} (< 1.0 is good)")
print(f"  Forecast Bias: {metrics['bias']:.3f} (close to 0 is good)")
print(f"  RMSSE: {metrics['rmsse']:.3f}")


# Example 10: Complete End-to-End Workflow
print("\n" + "=" * 80)
print("Example 10: Complete End-to-End Production Workflow")
print("=" * 80)

# 1. Load data
print("\n1. Loading and preparing data...")
data = sales_data.copy()

# 2. Check seasonality
print("2. Detecting seasonality...")
detector = SeasonalityDetector()
seasonality = detector.detect(data["sales"].values)
print(
    f"   Seasonality detected: {seasonality['has_seasonality']} (period: {seasonality['dominant_period']})"
)

# 3. Add holiday features
print("3. Adding holiday features...")
holiday_cal = HolidayCalendar(country="US")
holidays = holiday_cal.generate_features(data["date"])
data = pd.concat([data, holidays], axis=1)

# 4. Train forecaster
print("4. Training forecaster...")
forecaster = TemporalForecaster(
    horizon=30, frequency="D", quantiles=[0.05, 0.95]  # 90% prediction intervals
)

forecaster.fit(data=data, timestamp_col="date", target_col="sales")

# 5. Generate forecast
print("5. Generating forecast...")
forecast_result = forecaster.predict(steps=30, return_intervals=True)

# 6. Analyze results
print("6. Analysis complete!")
print("   Generated 30-day forecast")
print(f"   Mean prediction: {forecast_result['point_forecast'].mean():.2f}")
print(
    f"   Prediction interval width: {(forecast_result['upper_bound'] - forecast_result['lower_bound']).mean():.2f}"
)

# 7. Feature importance
print("7. Checking feature importance...")
importance = forecaster.get_feature_importance()
print(f"   Top 3 features: {importance['feature'].head(3).tolist()}")
print("   Temporal features working! ✅")

print("\n" + "=" * 80)
print("All examples completed successfully! ✅")
print("=" * 80)
