"""Healthcare domain templates."""

import numpy as np
import pandas as pd

from autoxgb.templates.base import DomainTemplate


class HealthcareTemplate(DomainTemplate):
    """Template for healthcare use cases.

    Supports:
    - Risk stratification
    - Readmission prediction
    - Disease progression modeling
    - Resource utilization forecasting
    """

    def __init__(self):
        """Initialize healthcare template."""
        super().__init__(
            template_name="healthcare_risk_stratification",
            domain="healthcare",
            use_case="risk_stratification",
            description="Patient risk stratification with clinical risk features",
        )

    def _configure(self) -> None:
        """Configure healthcare-specific settings."""
        self.required_features = [
            "age",
            "diagnosis_count",
        ]

        self.optional_features = [
            "comorbidity_score",
            "bmi",
            "prior_admissions",
            "emergency_visits",
            "medication_count",
            "length_of_stay",
            "lab_abnormalities",
            "vital_signs_abnormal",
            "social_risk_factors",
        ]

        self.evaluation_metrics = [
            "roc_auc",
            "precision",
            "recall",
            "f1_score",
        ]

        # Direct identifiers: flagged in validate_data, not dropped
        self.sensitive_columns = [
            "patient_name",
            "ssn",
            "medical_record_number",
            "email",
            "phone",
            "address",
            "date_of_birth",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply healthcare-specific feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Age-based risk stratification
        if "age" in df.columns:
            df["age_group"] = pd.cut(
                df["age"],
                bins=[0, 18, 40, 65, 80, np.inf],
                labels=["pediatric", "adult", "elderly", "geriatric", "very_old"],
                # Cut points belong to the higher group, matching the >= flags.
                right=False,
            )
            df["elderly"] = (df["age"] >= 65).astype(int)
            df["very_elderly"] = (df["age"] >= 80).astype(int)

        # Comorbidity burden
        if "diagnosis_count" in df.columns:
            df["high_comorbidity"] = (df["diagnosis_count"] >= 3).astype(int)
            df["complex_case"] = (df["diagnosis_count"] >= 5).astype(int)

        if "comorbidity_score" in df.columns:
            # Charlson Comorbidity Index categories
            df["cci_category"] = pd.cut(
                df["comorbidity_score"],
                bins=[0, 2, 4, 6, np.inf],
                labels=["low", "moderate", "high", "very_high"],
                include_lowest=True,
            )

        # BMI categories (clinical standard)
        if "bmi" in df.columns:
            df["bmi_category"] = pd.cut(
                df["bmi"],
                bins=[0, 18.5, 25, 30, 35, 40, np.inf],
                labels=["underweight", "normal", "overweight", "obese_1", "obese_2", "obese_3"],
                # WHO cut points are left-closed: 18.5 is normal, 30 is obese class I.
                right=False,
            )
            df["obesity"] = (df["bmi"] >= 30).astype(int)
            df["morbid_obesity"] = (df["bmi"] >= 40).astype(int)

        # Healthcare utilization
        if "prior_admissions" in df.columns:
            df["frequent_admissions"] = (df["prior_admissions"] >= 3).astype(int)
            df["very_frequent_admissions"] = (df["prior_admissions"] >= 5).astype(int)

        if "emergency_visits" in df.columns:
            df["high_ed_use"] = (df["emergency_visits"] >= 2).astype(int)

        if "length_of_stay" in df.columns:
            df["extended_stay"] = (df["length_of_stay"] > 7).astype(int)
            df["very_extended_stay"] = (df["length_of_stay"] > 14).astype(int)

        # Medication complexity
        if "medication_count" in df.columns:
            df["polypharmacy"] = (df["medication_count"] >= 5).astype(int)
            df["high_polypharmacy"] = (df["medication_count"] >= 10).astype(int)

        # Clinical complexity
        if "lab_abnormalities" in df.columns:
            df["multiple_abnormalities"] = (df["lab_abnormalities"] >= 2).astype(int)

        # Composite risk score
        risk_components = []

        if "age" in df.columns:
            risk_components.append((df["age"] >= 65).astype(int))
        if "comorbidity_score" in df.columns:
            risk_components.append((df["comorbidity_score"] >= 4).astype(int))
        if "prior_admissions" in df.columns:
            risk_components.append((df["prior_admissions"] >= 2).astype(int))
        if "emergency_visits" in df.columns:
            risk_components.append((df["emergency_visits"] >= 2).astype(int))

        if risk_components:
            df["composite_risk_flags"] = sum(risk_components)

        # Age-comorbidity interaction (important clinical indicator)
        if "age" in df.columns and "comorbidity_score" in df.columns:
            df["age_comorbidity_interaction"] = df["age"] * df["comorbidity_score"]

        return df


class ReadmissionPredictionTemplate(DomainTemplate):
    """Template for hospital readmission prediction."""

    def __init__(self):
        """Initialize readmission prediction template."""
        super().__init__(
            template_name="healthcare_readmission_prediction",
            domain="healthcare",
            use_case="readmission_prediction",
            description="30-day hospital readmission prediction",
        )

    def _configure(self) -> None:
        """Configure readmission prediction settings."""
        self.required_features = [
            "age",
            "length_of_stay",
            "discharge_disposition",
        ]

        self.optional_features = [
            "primary_diagnosis",
            "comorbidity_count",
            "prior_admissions_90d",
            "emergency_admission",
            "discharge_medications",
            "follow_up_scheduled",
            "home_health_services",
            "lab_tests_count",
            "procedures_count",
        ]

        self.evaluation_metrics = [
            "roc_auc",
            "precision",
            "recall",
            "f1_score",
        ]

        # Direct identifiers: flagged in validate_data, not dropped
        self.sensitive_columns = [
            "patient_name",
            "ssn",
            "mrn",
            "email",
        ]

    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply readmission-specific feature engineering.

        Args:
            data: Input DataFrame

        Returns:
            DataFrame with engineered features
        """
        df = data.copy()

        # Length of stay analysis
        if "length_of_stay" in df.columns:
            df["very_short_stay"] = (df["length_of_stay"] <= 1).astype(int)
            df["short_stay"] = (df["length_of_stay"] <= 3).astype(int)
            df["extended_stay"] = (df["length_of_stay"] > 7).astype(int)

        # Age risk
        if "age" in df.columns:
            df["high_risk_age"] = (df["age"] >= 75).astype(int)

        # Prior utilization
        if "prior_admissions_90d" in df.columns:
            df["recent_admission_history"] = (df["prior_admissions_90d"] > 0).astype(int)
            df["frequent_readmitter"] = (df["prior_admissions_90d"] >= 2).astype(int)

        # Admission type
        if "emergency_admission" in df.columns:
            df["emergency_flag"] = df["emergency_admission"].astype(int)

        # Discharge planning
        if "follow_up_scheduled" in df.columns:
            df["no_follow_up"] = (1 - df["follow_up_scheduled"]).astype(int)

        if "home_health_services" in df.columns:
            df["has_home_support"] = df["home_health_services"].astype(int)

        # Clinical complexity
        if "procedures_count" in df.columns:
            df["multiple_procedures"] = (df["procedures_count"] >= 2).astype(int)

        if "comorbidity_count" in df.columns:
            df["high_comorbidity_burden"] = (df["comorbidity_count"] >= 4).astype(int)

        # Medication complexity
        if "discharge_medications" in df.columns:
            df["complex_medication_regimen"] = (df["discharge_medications"] >= 5).astype(int)

        # Readmission risk score
        risk_factors = []
        if "age" in df.columns:
            risk_factors.append((df["age"] >= 75).astype(int))
        if "prior_admissions_90d" in df.columns:
            risk_factors.append((df["prior_admissions_90d"] > 0).astype(int))
        if "emergency_admission" in df.columns:
            risk_factors.append(df["emergency_admission"].astype(int))
        if "follow_up_scheduled" in df.columns:
            risk_factors.append((1 - df["follow_up_scheduled"]).astype(int))

        if risk_factors:
            df["readmission_risk_score"] = sum(risk_factors)

        return df
