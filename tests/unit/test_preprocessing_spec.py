"""Round trips for the data-only preprocessing specification."""

import json

import numpy as np
import pandas as pd
import pytest

from autoxgb.preprocessing.encoder import AutoEncoder
from autoxgb.preprocessing.spec import from_spec, to_spec


@pytest.mark.parametrize("categorical", ["auto", "target", "label"])
@pytest.mark.parametrize("numerical", ["standard", "minmax", "robust"])
def test_transform_after_json_round_trip(categorical, numerical):
    train = pd.DataFrame(
        {
            "z": np.arange(120, dtype=np.float32),
            "town": ["A", "A", None, "B"] * 30,
            "code": [20, 10, 20, 20] * 30,
        }
    )
    encoder = AutoEncoder(categorical, numerical)
    encoder.fit_transform(train, pd.Series([1, 1, 0, 0] * 30, name="target"))
    restored = from_spec(json.loads(json.dumps(to_spec(encoder), allow_nan=False, sort_keys=True)))
    batch = pd.DataFrame(
        {"code": [20, 10, 90], "town": [None, "B", "new"], "z": [np.nan, 1.0, 400.0]},
        index=[4, 6, 9],
    )
    assert to_spec(restored) == to_spec(encoder)
    assert restored.feature_names_ == encoder.feature_names_
    pd.testing.assert_frame_equal(
        restored.transform(batch), encoder.transform(batch), check_exact=True
    )


def test_reject_bad_spec():
    encoder = AutoEncoder().fit(pd.DataFrame({"a": [10, 20], "b": ["x", "y"]}))
    spec = to_spec(encoder)
    with pytest.raises(ValueError):
        from_spec(dict(spec, unknown=1))
    with pytest.raises(ValueError):
        from_spec(dict(spec, numerical=spec["numerical"] * 2))
    spec["numerical"][0]["scale"] = 0
    with pytest.raises(ValueError):
        from_spec(spec)
