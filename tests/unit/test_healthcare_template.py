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


def test_bmi_category_agrees_with_obesity_flags_on_every_boundary():
    out = _engineer([18.5, 25.0, 30.0, 35.0, 40.0, 29.99, 39.99])

    is_obese_class = out["bmi_category"].astype(str).str.startswith("obese_")
    assert (is_obese_class == (out["obesity"] == 1)).all()
    assert ((out["bmi_category"] == "obese_3") == (out["morbid_obesity"] == 1)).all()


def test_comorbidity_categories_include_zero_and_preserve_thresholds():
    scores = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, -1.0, None]
    out = HealthcareTemplate().engineer_features(pd.DataFrame({"comorbidity_score": scores}))
    categories = out["cci_category"]

    assert categories.iloc[:7].tolist() == [
        "low",
        "low",
        "moderate",
        "moderate",
        "high",
        "high",
        "very_high",
    ]
    assert categories.iloc[7:].isna().all()


@pytest.mark.parametrize(
    ("age", "age_group"),
    [
        (0, "pediatric"),
        (17, "pediatric"),
        (18, "adult"),
        (40, "elderly"),
        (65, "geriatric"),
        (79, "geriatric"),
        (80, "very_old"),
    ],
)
def test_age_group_cut_points_belong_to_higher_group(age, age_group):
    out = HealthcareTemplate().engineer_features(pd.DataFrame({"age": [age]}))

    assert out["age_group"].iloc[0] == age_group


def test_age_group_has_no_missing_values_and_agrees_with_very_elderly_flag():
    out = HealthcareTemplate().engineer_features(pd.DataFrame({"age": [0, 18, 40, 65, 80, 95]}))

    assert out["age_group"].notna().all()
    assert ((out["age_group"] == "very_old") == (out["very_elderly"] == 1)).all()
