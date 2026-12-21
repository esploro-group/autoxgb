"""Boundary checks for equipment age features."""

import pandas as pd

from autoxgb.templates.manufacturing import PredictiveMaintenanceTemplate


class TestPredictiveMaintenanceTemplate:
    def test_zero_and_upper_boundaries(self) -> None:
        ages = [0, 500, 1000, 1001, 5000, 5001, 10000, 10001, 20000, 20001]
        frame = pd.DataFrame({"equipment_age_hours": ages})
        result = PredictiveMaintenanceTemplate().engineer_features(frame)

        assert result["age_category"].notna().all()
        assert result["age_category"].tolist() == [
            "new",
            "new",
            "new",
            "young",
            "young",
            "mature",
            "mature",
            "old",
            "old",
            "very_old",
        ]

    def test_missing_age_is_not_new(self) -> None:
        frame = pd.DataFrame({"equipment_age_hours": [0.0, float("nan")]})
        result = PredictiveMaintenanceTemplate().engineer_features(frame)

        assert result.loc[0, "age_category"] == "new"
        assert pd.isna(result.loc[1, "age_category"])
