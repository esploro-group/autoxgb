"""Unit tests for the logistics template."""

import pandas as pd

from autoxgb.templates.logistics import LogisticsTemplate


class TestLogisticsTemplate:
    """Tests for shipment distance categories."""

    def test_zero_distance_is_local_but_missing_distance_stays_missing(self) -> None:
        shipments = pd.DataFrame({"distance": [0, 5, 10, 11, None]})

        result = LogisticsTemplate().engineer_features(shipments)

        assert result["distance_category"].iloc[:4].tolist() == ["local", "local", "local", "short"]
        assert pd.isna(result.loc[4, "distance_category"])

    def test_non_negative_distances_cover_every_category(self) -> None:
        shipments = pd.DataFrame({"distance": [0, 50, 100, 500, 501]})

        result = LogisticsTemplate().engineer_features(shipments)

        categories = result["distance_category"]
        assert categories.notna().all()
        assert categories.tolist() == ["local", "short", "medium", "long", "very_long"]
