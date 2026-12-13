"""Сборка выборки из выгрузок таблиц flats и buildings."""
from pathlib import Path

import pandas as pd

from src.cleaning import clean_data

ROOT = Path(__file__).resolve().parents[2]


def main():
    raw = ROOT / "data/raw"
    flats = pd.read_csv(raw / "sp_1_project_flats_202402291420.csv")
    buildings = pd.read_csv(raw / "sp_1_project_buildings_202402291420.csv")
    data = flats.rename(columns={"id": "flat_id"}).merge(
        buildings.rename(columns={"id": "building_id"}),
        on="building_id", how="left", validate="many_to_one", indicator=True,
    )
    if not data["_merge"].eq("both").all():
        raise ValueError("Для части квартир не найдено здание")
    clean = clean_data(data.drop(columns="_merge")).sort_values("flat_id")
    if clean.empty or not clean.flat_id.is_unique or clean[["flat_id", "building_id", "price"]].isna().any().any():
        raise ValueError("Проверьте идентификаторы и цену в исходных таблицах")
    output = ROOT / "data/ml/clean.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output, index=False, lineterminator="\n")
    print(f"Сохранено {len(clean)} квартир в {output}")


if __name__ == "__main__":
    main()
