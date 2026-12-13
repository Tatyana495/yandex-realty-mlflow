"""Регрессионные тесты очистки и кодирования категорий."""

import numpy as np
import pandas as pd

from src.cleaning import remove_invalid_areas
from src.ml.features import normalize_building_type, prepare_catboost_features


def test_building_type_normalization_equivalent_train_test():
    raw_train = pd.Series([1, 2.0, np.nan, "3.00", "brick"])
    raw_test = pd.Series(["1.0", "2", None, 3, "brick"])
    expected = ["1", "2", "unknown", "3", "brick"]
    assert normalize_building_type(raw_train).tolist() == expected
    assert normalize_building_type(raw_test).tolist() == expected


def test_catboost_features_reuse_same_normalization():
    data = pd.DataFrame({
        "building_type_int": [1.0, "1", None],
        "floor": [1, 2, 3], "floors_total": [5, 5, 5],
        "living_area": [20, 20, 20], "kitchen_area": [10, 10, 10],
        "total_area": [40, 40, 40], "rooms": [1, 1, 1],
    })
    assert prepare_catboost_features(data)["building_type_int"].tolist() == ["1", "1", "unknown"]


def test_remove_invalid_areas_boundaries():
    data = pd.DataFrame({
        "total_area": [0, -1, 40, 40, 40, 40, 40],
        "living_area": [0, 0, -1, 20, 20, 20, 30],
        "kitchen_area": [0, 0, 10, -1, 20, 20.01, 10],
    })
    cleaned = remove_invalid_areas(data)
    assert cleaned.index.tolist() == [0, 1]
    assert cleaned[["total_area", "living_area", "kitchen_area"]].values.tolist() == [
        [40.0, 20.0, 20.0], [40.0, 30.0, 10.0]
    ]
