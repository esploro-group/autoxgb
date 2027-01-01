"""Retail and e-commerce domain templates."""

import numpy as np
import pandas as pd

from autoxgb.templates.base import DomainTemplate


class RetailTemplate(DomainTemplate):
    """Template for retail and e-commerce use cases.

    Supports:
    - Customer churn prediction
    - Demand forecasting
    - Customer lifetime value
    - Product recommendation scoring
    """

    def __init__(self):
        """Initialize retail template."""
        super().__init__(
            template_name="retail_customer_churn",
            domain="retail",
            use_case="customer_churn",
            description="Customer churn prediction with engagement and purchase behavior",
        )

    def _configure(self) -> None:
        """Configure retail-specific settings."""
        self.required_features = [
            "customer_age",
            "days_since_last_purchase",
            "total_purchases",
        ]

        self.optional_features = [
            "customer_lifetime_value",
            "average_order_value",
            "purchase_frequency",
            "product_categories_purchased",
            "support_tickets",
            "email_engagement_rate",
            "app_usage_days",
            "discount_usage_rate",
            "return_rate",
        ]

        self.evaluation_metrics = [
            "roc_auc",
            "precision",
            "recall",
            "f1_score",
            "precision_at_5pct",
            "recall_at_5pct",
        ]

        # Direct identifiers: flagged in validate_data, not dropped
        self.sensitive_columns = [
            "email",
            "phone",
            "address",
            "name",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply retail-specific feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Recency features
        if "days_since_last_purchase" in df.columns:
            df["recency_segment"] = pd.cut(
                df["days_since_last_purchase"],
                bins=[0, 30, 90, 180, 365, np.inf],
                labels=["very_recent", "recent", "moderate", "at_risk", "churned"],
                include_lowest=True,
            )
            df["inactive_customer"] = (df["days_since_last_purchase"] > 180).astype(int)

        # Frequency features
        if "total_purchases" in df.columns:
            df["frequency_segment"] = pd.cut(
                df["total_purchases"],
                bins=[-np.inf, 0, 1, 5, 10, 20, np.inf],
                labels=[
                    "no_purchases",
                    "one_time",
                    "occasional",
                    "regular",
                    "frequent",
                    "loyal",
                ],
            )
            df["high_frequency"] = (df["total_purchases"] > 10).astype(int)

        # Monetary features
        if "customer_lifetime_value" in df.columns:
            df["log_clv"] = np.log1p(df["customer_lifetime_value"])
            df["value_segment"] = pd.cut(
                df["customer_lifetime_value"],
                bins=[0, 100, 500, 1000, 5000, np.inf],
                labels=["low", "medium", "high", "very_high", "vip"],
                include_lowest=True,
            )

        if "average_order_value" in df.columns:
            df["log_aov"] = np.log1p(df["average_order_value"])
            df["high_value_orders"] = (df["average_order_value"] > 200).astype(int)

        # RFM score (Recency, Frequency, Monetary)
        rfm_components = []
        if "days_since_last_purchase" in df.columns:
            # Lower is better for recency
            recency_score = 5 - pd.qcut(
                df["days_since_last_purchase"], q=5, labels=False, duplicates="drop"
            )
            rfm_components.append(recency_score)

        if "total_purchases" in df.columns:
            # Higher is better for frequency
            frequency_score = pd.qcut(df["total_purchases"], q=5, labels=False, duplicates="drop")
            rfm_components.append(frequency_score)

        if "customer_lifetime_value" in df.columns:
            # Higher is better for monetary
            monetary_score = pd.qcut(
                df["customer_lifetime_value"], q=5, labels=False, duplicates="drop"
            )
            rfm_components.append(monetary_score)

        if rfm_components:
            df["rfm_score"] = sum(rfm_components)

        # Engagement features
        if "email_engagement_rate" in df.columns:
            df["high_engagement"] = (df["email_engagement_rate"] > 0.3).astype(int)
            df["low_engagement"] = (df["email_engagement_rate"] < 0.1).astype(int)

        if "app_usage_days" in df.columns:
            df["active_app_user"] = (df["app_usage_days"] > 15).astype(int)

        # Behavior features
        if "discount_usage_rate" in df.columns:
            df["discount_dependent"] = (df["discount_usage_rate"] > 0.7).astype(int)

        if "return_rate" in df.columns:
            df["high_return_rate"] = (df["return_rate"] > 0.2).astype(int)

        # Support interaction
        if "support_tickets" in df.columns:
            df["has_support_issues"] = (df["support_tickets"] > 0).astype(int)
            df["frequent_support"] = (df["support_tickets"] > 3).astype(int)

        # Diversity features
        if "product_categories_purchased" in df.columns:
            df["single_category"] = (df["product_categories_purchased"] == 1).astype(int)
            df["diverse_shopper"] = (df["product_categories_purchased"] > 5).astype(int)

        # Churn risk score
        risk_factors = []
        if "days_since_last_purchase" in df.columns:
            risk_factors.append((df["days_since_last_purchase"] > 90).astype(int))
        if "email_engagement_rate" in df.columns:
            risk_factors.append((df["email_engagement_rate"] < 0.1).astype(int))
        if "support_tickets" in df.columns:
            risk_factors.append((df["support_tickets"] > 2).astype(int))

        if risk_factors:
            df["churn_risk_flags"] = sum(risk_factors)

        return df


class DemandForecastingTemplate(DomainTemplate):
    """Template for demand forecasting use cases."""

    def __init__(self):
        """Initialize demand forecasting template."""
        super().__init__(
            template_name="retail_demand_forecasting",
            domain="retail",
            use_case="demand_forecasting",
            description="Product demand forecasting for inventory optimization",
        )

    def _configure(self) -> None:
        """Configure demand forecasting settings."""
        self.required_features = [
            "product_id",
            "date",
            "historical_sales",
        ]

        self.optional_features = [
            "price",
            "promotions",
            "seasonality_index",
            "day_of_week",
            "month",
            "holiday_indicator",
            "competitor_price",
            "inventory_level",
            "web_traffic",
        ]

        self.evaluation_metrics = [
            "mae",
            "rmse",
            "mape",
            "r2_score",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply demand forecasting feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Time-based features
        if "date" in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df["date"]):
                df["date"] = pd.to_datetime(df["date"])

            df["day_of_week"] = df["date"].dt.dayofweek
            df["day_of_month"] = df["date"].dt.day
            df["month"] = df["date"].dt.month
            df["quarter"] = df["date"].dt.quarter
            df["week_of_year"] = df["date"].dt.isocalendar().week
            df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
            df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
            df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

        # Lag features (for time series)
        if "historical_sales" in df.columns and "product_id" in df.columns:
            df = df.sort_values(["product_id", "date"])

            for lag in [1, 7, 14, 30]:
                df[f"sales_lag_{lag}"] = df.groupby("product_id")["historical_sales"].shift(lag)

            # Rolling averages
            for window in [7, 14, 30]:
                df[f"sales_rolling_mean_{window}"] = (
                    df.groupby("product_id")["historical_sales"]
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .reset_index(level=0, drop=True)
                )

        # Price features
        if "price" in df.columns:
            df["log_price"] = np.log1p(df["price"])

            if "competitor_price" in df.columns:
                df["price_ratio"] = df["price"] / (df["competitor_price"] + 1)
                df["price_competitive"] = (df["price"] <= df["competitor_price"]).astype(int)

        # Promotion features
        if "promotions" in df.columns:
            df["on_promotion"] = (df["promotions"] > 0).astype(int)

        return df
