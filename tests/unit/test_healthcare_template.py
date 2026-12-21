"""Unit tests for the healthcare template's feature engineering."""

import pandas as pd
import pytest

from autoxgb.templates.healthcare import HealthcareTemplate


def _engineer(bmi_values):
    return HealthcareTemplate().engineer_features(pd.DataFrame({"bmi": bmi_values}))


@pytest.mark.parametrize(
    ("bmi", "category", "obesity", "morbid_obesity"),
    [
        (0.0, "underweight", 0, 0),
        (18.4, "underweight", 0, 0),
        (18.5, "normal", 0, 0),
        (24.9, "normal", 0, 0),
        (25.0, "overweight", 0, 0),
        (29.9, "overweight", 0, 0),
        (30.0, "obese_1", 1, 0),
        (34.9, "obese_1", 1, 0),
        (35.0, "obese_2", 1, 0),
        (39.9, "obese_2", 1, 0),
        (40.0, "obese_3", 1, 1),
        (55.0, "obese_3", 1, 1),
    ],
)
def test_bmi_category_uses_who_cut_points(bmi, category, obesity, morbid_obesity):
    out = _engineer([bmi])

    assert out["bmi_category"].iloc[0] == category
    assert out["obesity"].iloc[0] == obesity
    assert out["morbid_obesity"].iloc[0] == morbid_obesity


def _engineer_scores(scores):
    return HealthcareTemplate().engineer_features(pd.DataFrame({"comorbidity_score": scores}))


@pytest.mark.parametrize(
    ("score", "category"),
    [
        (0, "low"),
        (1, "low"),
        (2, "low"),
        (3, "moderate"),
        (4, "moderate"),
        (5, "high"),
        (6, "high"),
        (7, "very_high"),
    ],
)
def test_cci_category_includes_zero(score, category):
    out = _engineer_scores([score])

    assert out["cci_category"].iloc[0] == category


def test_cci_category_has_no_nan_for_non_negative_scores():
    out = _engineer_scores(list(range(0, 21)))

    assert out["cci_category"].notna().all()


def test_bmi_category_agrees_with_obesity_flags_on_every_boundary():
    out = _engineer([18.5, 25.0, 30.0, 35.0, 40.0, 29.99, 39.99])

    is_obese_class = out["bmi_category"].astype(str).str.startswith("obese_")
    assert (is_obese_class == (out["obesity"] == 1)).all()
    assert ((out["bmi_category"] == "obese_3") == (out["morbid_obesity"] == 1)).all()
