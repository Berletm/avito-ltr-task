"""Small contracts for the existing stacking and blending entry points."""
import numpy as np
import pandas as pd

from avito_ltr_task import blend_c2
from avito_ltr_task import stack3_inference


def test_equal_percentile_blend_preserves_group_boundaries():
    frame = pd.DataFrame({"search_id": ["a", "a", "b", "b"]})
    features = [f"f{i}" for i in range(41)]
    for feature in features:
        frame[feature] = [1., 2., 3., 4.]

    class Model:
        feature_names_ = features
        def __init__(self, values):
            self.values = values
        def predict(self, data):
            assert list(data.columns) == features
            return np.array(self.values)

    result = blend_c2.predict_blend(frame, [Model([1, 2, 1, 2]), Model([2, 1, 1, 2])])
    np.testing.assert_array_equal(result.to_numpy(), [.75, .75, .5, 1.])


def test_stack_predictions_preserve_categorical_unknown_and_rank_order():
    features = ["category", "location_id"] + [f"f{i}" for i in range(39)]
    data = pd.DataFrame({"search_id": ["a", "a", "b", "b"], "category": [1, 2, 1, 2],
                         "location_id": [10, 10, 11, 11]})
    for feature in features[2:]:
        data[feature] = 0.
    categories = {
        "category": pd.CategoricalDtype(categories=[1]),
        "location_id": pd.CategoricalDtype(categories=[10, 11]),
    }

    class Cat:
        feature_names_ = features
        def predict(self, frame):
            assert list(frame.columns) == features
            return np.array([3., 2., 1., 0.])

    class Other:
        def predict(self, frame, **kwargs):
            assert list(frame.columns) == features
            assert str(frame.category.dtype) == "category"
            assert frame.category.isna().tolist() == [False, True, False, True]
            return np.array([0., 1., 1., 0.])

    class Meta:
        def predict(self, frame):
            assert frame.columns.tolist() == ["CatBoost", "LightGBM", "XGBoost"]
            return frame.sum(axis=1).to_numpy()

    raw, result = stack3_inference.predict_stack(data, (Cat(), Other(), Other(), Meta()), categories)
    np.testing.assert_array_equal(raw.CatBoost, [3., 2., 1., 0.])
    np.testing.assert_array_equal(result, [2., 2.5, 3., 1.5])
