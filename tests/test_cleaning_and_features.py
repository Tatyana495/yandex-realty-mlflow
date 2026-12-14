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


def test_missing_values_preserved():
    """Проверяет сохранение пропусков до разделения выборки."""
    from src.cleaning import clean_missing_values

    data = pd.DataFrame({
        "rooms": [1, 1, 2, 2],
        "kitchen_area": [10, 0, np.nan, 15],
        "living_area": [20, np.nan, 0, 35],
    })

    result = clean_missing_values(data)

    assert result["kitchen_area"].isna().sum() == 2
    assert result["living_area"].isna().sum() == 2

    expected = [False, True, True, False]

    assert result["kitchen_area_missing"].tolist() == expected
    assert result["living_area_missing"].tolist() == expected

    assert result.loc[0, "kitchen_area"] == 10
    assert result.loc[0, "living_area"] == 20
    assert result.loc[3, "kitchen_area"] == 15
    assert result.loc[3, "living_area"] == 35

    pd.testing.assert_frame_equal(
        result,
        clean_missing_values(result)
    )


def test_ratios_and_unknowns():
    data = pd.DataFrame(dict(building_type_int=[1, None], floor=[2, 3],
                             floors_total=[4, 0], rooms=[2, 0], total_area=[60, 45],
                             living_area=[30, np.nan], kitchen_area=[12, 9]))
    out = prepare_catboost_features(data)
    assert out.loc[0, 'relative_floor'] == .5
    assert out.loc[0, 'area_per_room'] == 30
    assert out.loc[0, 'living_share'] == .5
    assert out.loc[0, 'kitchen_share'] == .2
    assert out.loc[1, ['relative_floor', 'area_per_room', 'living_share']].isna().all()


def test_split_by_house():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from src.ml import split_data

    with TemporaryDirectory() as tmp, patch.object(split_data, 'ROOT', Path(tmp)):
        folder = Path(tmp) / 'data/ml'
        folder.mkdir(parents=True)
        (Path(tmp) / 'params.yaml').write_text('split: {test_size: 0.2, random_state: 42}')
        df = pd.DataFrame({'flat_id': range(40), 'building_id': np.repeat(range(10), 4),
                           'price': np.arange(40) + 1000000})
        df.to_csv(folder / 'clean.csv', index=False)
        split_data.main()
        train, test = (pd.read_csv(folder / f'{key}.csv') for key in ['train', 'test'])
        assert set(train.building_id).isdisjoint(test.building_id)
        assert sorted([*train.flat_id, *test.flat_id]) == list(range(40))
        before = (folder / 'train.csv').read_bytes()
        split_data.main()
        assert before == (folder / 'train.csv').read_bytes()
