"""Подготовка признаков квартиры и типа дома для Ridge и CatBoost."""

from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd


def normalize_building_type(values: pd.Series) -> pd.Series:
    """Приводит код типа дома к строке.

    Значения 1, 1.0 и "1.0" обозначают один тип дома. Пропуски получают код "unknown".
    """
    def normalize(value):
        if pd.isna(value):
            return "unknown"
        raw = str(value).strip()
        if not raw or raw.lower() in {"nan", "none", "null", "<na>"}:
            return "unknown"
        try:
            number = Decimal(raw)
            if number.is_finite():
                return str(int(number)) if number == number.to_integral_value() else format(number.normalize(), "f")
        except (InvalidOperation, ValueError):
            pass
        return raw

    return values.map(normalize).astype(str)


def prepare_catboost_features(data: pd.DataFrame) -> pd.DataFrame:
    """Добавляет относительный этаж, доли площадей и площадь на комнату."""
    x = data.copy()
    x["building_type_int"] = normalize_building_type(x["building_type_int"])

    for column in x.columns.difference(["building_type_int"]):
        x[column] = pd.to_numeric(x[column], errors="coerce")

    # Если знаменатель равен нулю, отношение остаётся пропущенным.
    def safe_ratio(numerator: str, denominator: str):
        return x[numerator] / x[denominator].replace(0, np.nan)

    x["relative_floor"] = safe_ratio("floor", "floors_total")
    x["living_share"] = safe_ratio("living_area", "total_area")
    x["kitchen_share"] = safe_ratio("kitchen_area", "total_area")
    x["area_per_room"] = x["total_area"] / x["rooms"].replace(0, np.nan)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x
