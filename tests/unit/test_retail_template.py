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

    def test_zero_purchases_get_no_purchases_segment(self) -> None:
        """Customers with no purchases get their own frequency segment."""
        df = pd.DataFrame({"total_purchases": [0, 1, 2, 6, 11, 25]})

        result = RetailTemplate().engineer_features(df)

        assert list(result["frequency_segment"]) == [
            "no_purchases",
            "one_time",
            "occasional",
            "regular",
            "frequent",
            "loyal",
        ]

    def test_missing_purchases_stay_missing(self) -> None:
        """A missing purchase count is not treated as zero purchases."""
        df = pd.DataFrame({"total_purchases": [float("nan"), 0, 1, 2, 6, 11]})

        result = RetailTemplate().engineer_features(df)

        assert pd.isna(result.loc[0, "frequency_segment"])
        assert result.loc[1, "frequency_segment"] == "no_purchases"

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
