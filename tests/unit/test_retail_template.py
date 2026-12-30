"""Unit tests for the retail template."""

import pandas as pd

from autoxgb.templates.retail import RetailTemplate


class TestRetailTemplate:
    """Tests for RetailTemplate feature engineering."""

    @staticmethod
    def _customers() -> pd.DataFrame:
        """Create customers spanning every recency and value bin."""
        return pd.DataFrame(
            {
                "days_since_last_purchase": [0, 1, 10, 31, 60, 91, 120, 181, 300, 366],
                "total_purchases": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "customer_lifetime_value": [0, 50, 100, 250, 500, 750, 1000, 2500, 5000, 6000],
            }
        )

    def test_zero_recency_and_value_get_first_segments(self) -> None:
        """Customers at zero are segmented instead of left blank."""
        result = RetailTemplate().engineer_features(self._customers())

        assert result.loc[0, "recency_segment"] == "very_recent"
        assert result.loc[0, "value_segment"] == "low"

    def test_every_customer_gets_recency_and_value_segments(self) -> None:
        """No customer in range is left without a segment."""
        result = RetailTemplate().engineer_features(self._customers())

        assert result["recency_segment"].notna().all()
        assert result["value_segment"].notna().all()
        assert result.loc[1, "recency_segment"] == "very_recent"
        assert result.loc[1, "value_segment"] == "low"

    def test_get_template_info_returns_independent_lists(self) -> None:
        """Editing template information does not change the template."""
        template = RetailTemplate()

        required = template.required_features.copy()
        optional = template.optional_features.copy()
        metrics = template.evaluation_metrics.copy()
        sensitive = template.sensitive_columns.copy()

        info = template.get_template_info()

        info["required_features"].append("account_note")
        info["optional_features"].clear()
        info["evaluation_metrics"].clear()
        info["sensitive_columns"].clear()

        assert template.required_features == required
        assert template.optional_features == optional
        assert template.evaluation_metrics == metrics
        assert template.sensitive_columns == sensitive

        df = pd.DataFrame(
            {
                "customer_age": [30],
                "days_since_last_purchase": [3],
                "total_purchases": [2],
                "email": ["redacted"],
            }
        )

        result = template.validate_data(df)

        assert result["valid"] is True
        assert result["errors"] == []
        assert result["sensitive_columns"] == ["email"]
