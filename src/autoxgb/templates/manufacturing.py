"""Manufacturing domain templates."""

import numpy as np
import pandas as pd

from autoxgb.templates.base import DomainTemplate


class ManufacturingTemplate(DomainTemplate):
    """Template for manufacturing use cases.

    Supports:
    - Quality control and defect detection
    - Predictive maintenance
    - Production optimization
    - Equipment failure prediction
    """

    def __init__(self):
        """Initialize manufacturing template."""
        super().__init__(
            template_name="manufacturing_quality_control",
            domain="manufacturing",
            use_case="quality_control",
            description="Defect detection and quality control for manufacturing processes",
        )

    def _configure(self) -> None:
        """Configure manufacturing-specific settings."""
        self.required_features = [
            "production_line",
            "product_type",
            "measurement_value",
        ]

        self.optional_features = [
            "temperature",
            "pressure",
            "humidity",
            "vibration",
            "speed",
            "material_grade",
            "operator_id",
            "shift",
            "maintenance_hours_ago",
            "batch_id",
        ]

        self.evaluation_metrics = [
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply manufacturing-specific feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Process parameter features
        process_params = ["temperature", "pressure", "humidity", "vibration", "speed"]

        for param in process_params:
            if param in df.columns:
                # Statistical features
                df[f"{param}_squared"] = df[param] ** 2

                # Deviation from mean (by product type)
                if "product_type" in df.columns:
                    df[f"{param}_deviation"] = df.groupby("product_type")[param].transform(
                        lambda x: (x - x.mean()) / (x.std() + 1e-6)
                    )

        # Measurement tolerance
        if "measurement_value" in df.columns and "product_type" in df.columns:
            # Calculate tolerance violations
            product_means = df.groupby("product_type")["measurement_value"].transform("mean")
            product_stds = df.groupby("product_type")["measurement_value"].transform("std")

            df["measurement_deviation"] = (df["measurement_value"] - product_means) / (
                product_stds + 1e-6
            )
            df["out_of_tolerance"] = (np.abs(df["measurement_deviation"]) > 2).astype(int)

        # Shift and operator features
        if "shift" in df.columns:
            df["night_shift"] = (df["shift"].astype(str).str.lower() == "night").astype(int)

        # Maintenance window
        if "maintenance_hours_ago" in df.columns:
            df["recent_maintenance"] = (df["maintenance_hours_ago"] < 24).astype(int)
            df["overdue_maintenance"] = (df["maintenance_hours_ago"] > 168).astype(int)  # >1 week
            df["log_maintenance_hours"] = np.log1p(df["maintenance_hours_ago"])

        # Production line features
        if "production_line" in df.columns:
            # Line-specific defect rates (would need historical data)
            line_defect_rate = df.groupby("production_line").size()
            df["production_line_volume"] = df["production_line"].map(line_defect_rate)

        # Environmental stability
        env_params = ["temperature", "pressure", "humidity"]
        stable_counts = []

        for param in env_params:
            if param in df.columns and "product_type" in df.columns:
                param_std = df.groupby("product_type")[param].transform("std")
                param_dev = df.groupby("product_type")[param].transform(
                    lambda x: np.abs(x - x.mean())
                )
                stable = (param_dev < param_std).astype(int)
                stable_counts.append(stable)

        if stable_counts:
            df["environmental_stability"] = sum(stable_counts)

        # Interaction features
        if "temperature" in df.columns and "pressure" in df.columns:
            df["temp_pressure_interaction"] = df["temperature"] * df["pressure"]

        if "speed" in df.columns and "vibration" in df.columns:
            df["speed_vibration_ratio"] = df["speed"] / (df["vibration"] + 1)

        return df


class PredictiveMaintenanceTemplate(DomainTemplate):
    """Template for predictive maintenance use cases."""

    def __init__(self):
        """Initialize predictive maintenance template."""
        super().__init__(
            template_name="manufacturing_predictive_maintenance",
            domain="manufacturing",
            use_case="predictive_maintenance",
            description="Equipment failure prediction and maintenance optimization",
        )

    def _configure(self) -> None:
        """Configure predictive maintenance settings."""
        self.required_features = [
            "equipment_id",
            "equipment_age_hours",
            "sensor_reading",
        ]

        self.optional_features = [
            "temperature",
            "vibration",
            "power_consumption",
            "operating_hours",
            "last_maintenance_days",
            "failure_count",
            "load_factor",
            "rpm",
            "pressure",
        ]

        self.evaluation_metrics = [
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply predictive maintenance feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Age-based features
        if "equipment_age_hours" in df.columns:
            df["log_age"] = np.log1p(df["equipment_age_hours"])
            df["age_category"] = pd.cut(
                df["equipment_age_hours"],
                bins=[0, 1000, 5000, 10000, 20000, np.inf],
                include_lowest=True,
                labels=["new", "young", "mature", "old", "very_old"],
            )

        # Operating hours features
        if "operating_hours" in df.columns:
            df["log_operating_hours"] = np.log1p(df["operating_hours"])
            df["high_utilization"] = (df["operating_hours"] > 160).astype(int)  # >20 days/month

        # Maintenance history
        if "last_maintenance_days" in df.columns:
            df["maintenance_overdue"] = (df["last_maintenance_days"] > 180).astype(int)
            df["recent_maintenance"] = (df["last_maintenance_days"] < 30).astype(int)

        if "failure_count" in df.columns:
            df["has_failure_history"] = (df["failure_count"] > 0).astype(int)
            df["frequent_failures"] = (df["failure_count"] > 3).astype(int)

        # Sensor-based features
        sensor_features = ["temperature", "vibration", "power_consumption", "pressure", "rpm"]

        for sensor in sensor_features:
            if sensor in df.columns:
                # Anomaly detection via z-score
                if "equipment_id" in df.columns:
                    sensor_mean = df.groupby("equipment_id")[sensor].transform("mean")
                    sensor_std = df.groupby("equipment_id")[sensor].transform("std")
                    df[f"{sensor}_zscore"] = (df[sensor] - sensor_mean) / (sensor_std + 1e-6)
                    df[f"{sensor}_anomaly"] = (np.abs(df[f"{sensor}_zscore"]) > 3).astype(int)

                # Rate of change
                if "equipment_id" in df.columns:
                    df[f"{sensor}_change"] = df.groupby("equipment_id")[sensor].diff()

        # Vibration analysis (common failure indicator)
        if "vibration" in df.columns:
            df["high_vibration"] = (df["vibration"] > df["vibration"].quantile(0.9)).astype(int)

        # Power consumption patterns
        if "power_consumption" in df.columns:
            if "equipment_id" in df.columns:
                baseline_power = df.groupby("equipment_id")["power_consumption"].transform("median")
                df["power_ratio"] = df["power_consumption"] / (baseline_power + 1)
                df["power_spike"] = (df["power_ratio"] > 1.5).astype(int)

        # Load factor
        if "load_factor" in df.columns:
            df["overload"] = (df["load_factor"] > 0.9).astype(int)
            df["underload"] = (df["load_factor"] < 0.3).astype(int)

        # Composite health score
        health_indicators = []
        if "last_maintenance_days" in df.columns:
            health_indicators.append((df["last_maintenance_days"] > 180).astype(int))
        if "failure_count" in df.columns:
            health_indicators.append((df["failure_count"] > 2).astype(int))
        if "vibration" in df.columns:
            health_indicators.append((df["vibration"] > df["vibration"].quantile(0.8)).astype(int))

        if health_indicators:
            df["health_risk_score"] = sum(health_indicators)

        return df
