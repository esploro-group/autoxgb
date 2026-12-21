"""Logistics and supply chain domain templates."""

import numpy as np
import pandas as pd

from autoxgb.templates.base import DomainTemplate


class LogisticsTemplate(DomainTemplate):
    """Template for logistics and supply chain use cases.

    Supports:
    - Delivery time prediction
    - Route optimization scoring
    - Inventory demand forecasting
    - Shipment delay prediction
    """

    def __init__(self):
        """Initialize logistics template."""
        super().__init__(
            template_name="logistics_delivery_prediction",
            domain="logistics",
            use_case="delivery_prediction",
            description="Delivery time estimation and delay prediction for supply chain optimization",
        )

    def _configure(self) -> None:
        """Configure logistics-specific settings."""
        self.required_features = [
            "distance",
            "origin_zone",
            "destination_zone",
        ]

        self.optional_features = [
            "package_weight",
            "package_volume",
            "delivery_priority",
            "traffic_conditions",
            "weather_conditions",
            "day_of_week",
            "time_of_day",
            "carrier",
            "vehicle_type",
            "driver_experience",
            "historical_delays",
        ]

        self.evaluation_metrics = [
            "mae",
            "rmse",
            "mape",
            "r2_score",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply logistics-specific feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Distance features
        if "distance" in df.columns:
            df["log_distance"] = np.log1p(df["distance"])
            df["distance_category"] = pd.cut(
                df["distance"],
                bins=[0, 10, 50, 100, 500, np.inf],
                labels=["local", "short", "medium", "long", "very_long"],
                include_lowest=True,
            )
            df["long_distance"] = (df["distance"] > 100).astype(int)

        # Package characteristics
        if "package_weight" in df.columns:
            df["log_weight"] = np.log1p(df["package_weight"])
            df["heavy_package"] = (df["package_weight"] > 50).astype(int)

            if "package_volume" in df.columns:
                # Density = weight / volume
                df["package_density"] = df["package_weight"] / (df["package_volume"] + 1)
                df["bulky_package"] = (df["package_density"] < 0.5).astype(int)

        # Time-based features
        if "day_of_week" in df.columns:
            df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
            df["is_monday"] = (df["day_of_week"] == 0).astype(int)  # Busiest day

        if "time_of_day" in df.columns:
            # Assuming time_of_day is hour of day (0-23)
            df["rush_hour"] = (
                ((df["time_of_day"] >= 7) & (df["time_of_day"] <= 9))
                | ((df["time_of_day"] >= 17) & (df["time_of_day"] <= 19))
            ).astype(int)
            df["off_peak"] = ((df["time_of_day"] < 6) | (df["time_of_day"] > 20)).astype(int)

        # Delivery priority
        if "delivery_priority" in df.columns:
            df["express_delivery"] = (
                df["delivery_priority"].astype(str).str.lower() == "express"
            ).astype(int)
            df["standard_delivery"] = (
                df["delivery_priority"].astype(str).str.lower() == "standard"
            ).astype(int)

        # Weather impact
        if "weather_conditions" in df.columns:
            adverse_weather = ["rain", "snow", "storm", "fog"]
            df["adverse_weather"] = (
                df["weather_conditions"].astype(str).str.lower().isin(adverse_weather)
            ).astype(int)

        if "traffic_conditions" in df.columns:
            df["heavy_traffic"] = (
                df["traffic_conditions"].astype(str).str.lower() == "heavy"
            ).astype(int)

        # Carrier and vehicle features
        if "driver_experience" in df.columns:
            df["experienced_driver"] = (df["driver_experience"] > 2).astype(int)  # >2 years
            df["new_driver"] = (df["driver_experience"] < 0.5).astype(int)  # <6 months

        # Historical performance
        if "historical_delays" in df.columns:
            df["has_delay_history"] = (df["historical_delays"] > 0).astype(int)
            df["frequent_delays"] = (df["historical_delays"] >= 3).astype(int)

        # Route complexity
        complexity_factors = []
        if "distance" in df.columns:
            complexity_factors.append((df["distance"] > 200).astype(int))
        if "traffic_conditions" in df.columns:
            complexity_factors.append(
                (df["traffic_conditions"].astype(str).str.lower() == "heavy").astype(int)
            )
        if "weather_conditions" in df.columns:
            complexity_factors.append(df["adverse_weather"])

        if complexity_factors:
            df["route_complexity_score"] = sum(complexity_factors)

        # Delivery risk factors
        risk_factors = []
        if "distance" in df.columns:
            risk_factors.append((df["distance"] > 500).astype(int))
        if "weather_conditions" in df.columns:
            risk_factors.append(df["adverse_weather"])
        if "historical_delays" in df.columns:
            risk_factors.append((df["historical_delays"] > 2).astype(int))

        if risk_factors:
            df["delivery_risk_score"] = sum(risk_factors)

        return df


class SupplyChainTemplate(DomainTemplate):
    """Template for supply chain optimization."""

    def __init__(self):
        """Initialize supply chain template."""
        super().__init__(
            template_name="logistics_supply_chain_optimization",
            domain="logistics",
            use_case="supply_chain",
            description="Inventory optimization and demand forecasting for supply chain management",
        )

    def _configure(self) -> None:
        """Configure supply chain settings."""
        self.required_features = [
            "product_id",
            "location_id",
            "current_stock",
        ]

        self.optional_features = [
            "lead_time_days",
            "reorder_point",
            "safety_stock",
            "demand_variability",
            "supplier_reliability",
            "seasonality_factor",
            "promotion_active",
            "competitor_stockout",
        ]

        self.evaluation_metrics = [
            "mae",
            "rmse",
            "mape",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply supply chain feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Inventory position
        if "current_stock" in df.columns:
            df["log_stock"] = np.log1p(df["current_stock"])
            df["out_of_stock"] = (df["current_stock"] == 0).astype(int)
            df["low_stock"] = (df["current_stock"] < 10).astype(int)

            if "reorder_point" in df.columns:
                df["below_reorder_point"] = (df["current_stock"] < df["reorder_point"]).astype(int)
                df["stock_buffer"] = df["current_stock"] - df["reorder_point"]

            if "safety_stock" in df.columns:
                df["below_safety_stock"] = (df["current_stock"] < df["safety_stock"]).astype(int)

        # Lead time risk
        if "lead_time_days" in df.columns:
            df["long_lead_time"] = (df["lead_time_days"] > 14).astype(int)
            df["very_long_lead_time"] = (df["lead_time_days"] > 30).astype(int)

        # Demand characteristics
        if "demand_variability" in df.columns:
            df["high_variability"] = (df["demand_variability"] > 0.5).astype(int)
            df["stable_demand"] = (df["demand_variability"] < 0.2).astype(int)

        # Supplier risk
        if "supplier_reliability" in df.columns:
            df["unreliable_supplier"] = (df["supplier_reliability"] < 0.8).astype(int)
            df["reliable_supplier"] = (df["supplier_reliability"] > 0.95).astype(int)

        # Seasonal factors
        if "seasonality_factor" in df.columns:
            df["peak_season"] = (df["seasonality_factor"] > 1.5).astype(int)
            df["off_season"] = (df["seasonality_factor"] < 0.7).astype(int)

        # Market dynamics
        if "promotion_active" in df.columns:
            df["promotion_flag"] = df["promotion_active"].astype(int)

        if "competitor_stockout" in df.columns:
            df["competitive_advantage"] = df["competitor_stockout"].astype(int)

        # Stockout risk score
        risk_components = []
        if "current_stock" in df.columns and "reorder_point" in df.columns:
            risk_components.append((df["current_stock"] < df["reorder_point"]).astype(int))
        if "lead_time_days" in df.columns:
            risk_components.append((df["lead_time_days"] > 21).astype(int))
        if "supplier_reliability" in df.columns:
            risk_components.append((df["supplier_reliability"] < 0.9).astype(int))

        if risk_components:
            df["stockout_risk_score"] = sum(risk_components)

        return df
