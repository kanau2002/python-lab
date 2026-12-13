# gpkgs_to_gpkg の出力 gpkg から、市町村ごとの面積を 1 つの CSV にまとめる。
# 各 gpkg の municipalities レイヤー（市町村ごとに 1 行の集計）だけを読む。
# input/ にある *.gpkg ごとに「{ファイル名}総面積」の列を作る（例: PV.gpkg → PV総面積）。
# 面積の単位はすべて km2（小数点以下 3 桁）。市町村面積の降順に並べる。

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

base = Path(__file__).parent
INPUT_DIR = base / "input"
OUTPUT_PATH = base / "output" / "statistics.csv"

LAYER = "municipalities"   # gpkgs_to_gpkg の MUNICIPALITIES_LAYER
M2_PER_KM2 = 1_000_000
ENCODING = "utf-8-sig"     # Excel で開いても日本語が文字化けしないよう BOM を付ける
FLOAT_FORMAT = "%.3f"      # 小数点以下 3 桁に丸める（km2 なので 1,000 m2 単位）

KEYS = ["prefecture", "市町村名"]
MUNICIPALITY_AREA_COL = "市町村面積"


def read_municipalities(gpkg_path: Path, layer: str, m2_per_km2: float) -> pd.DataFrame:
    """municipalities レイヤーを読み、面積を km2 にして返す。

    gpkgs_to_gpkg の列名は parking_area_m2 だが、中身はその gpkg のポリゴンの総面積（PV.gpkg なら PV）。
    """
    df = gpd.read_file(gpkg_path, layer=layer, ignore_geometry=True)
    return pd.DataFrame({
        "prefecture": df["prefecture"],
        "市町村名": df["municipality"],
        MUNICIPALITY_AREA_COL: df["area_m2"] / m2_per_km2,
        f"{gpkg_path.stem}総面積": df["parking_area_m2"] / m2_per_km2,
    })


def merge_tables(tables: list[pd.DataFrame], keys: list[str], area_col: str) -> pd.DataFrame:
    """市町村ごとに横に結合する。市町村面積は全ファイルで同じはずなので、違えば止める。

    そのファイルにない市町村の総面積は NULL のまま（0 と区別する）。
    """
    merged = tables[0]
    for table in tables[1:]:
        merged = merged.merge(table, on=keys, how="outer", suffixes=("", "_other"))
        other_col = f"{area_col}_other"
        both = merged[area_col].notna() & merged[other_col].notna()
        if not np.allclose(merged.loc[both, area_col], merged.loc[both, other_col]):
            raise ValueError(f"{area_col} がファイルによって違います（境界データが違う可能性があります）")
        merged[area_col] = merged[area_col].fillna(merged[other_col])
        merged = merged.drop(columns=other_col)
    return merged


def main() -> None:
    gpkg_files = sorted(INPUT_DIR.glob("*.gpkg"))
    if not gpkg_files:
        raise FileNotFoundError(f"No .gpkg files found in {INPUT_DIR}")

    tables = [read_municipalities(p, layer=LAYER, m2_per_km2=M2_PER_KM2) for p in gpkg_files]
    merged = merge_tables(tables, keys=KEYS, area_col=MUNICIPALITY_AREA_COL)

    # CSV には都道府県の列を入れないので、同名の市町村があると区別できない
    duplicated = sorted(set(merged.loc[merged["市町村名"].duplicated(), "市町村名"]))
    if duplicated:
        print(f"warning: 複数の都道府県にある市町村名: {', '.join(duplicated)}")

    total_cols = [f"{p.stem}総面積" for p in gpkg_files]
    result = merged.sort_values(MUNICIPALITY_AREA_COL, ascending=False)[["市町村名", MUNICIPALITY_AREA_COL, *total_cols]]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding=ENCODING, float_format=FLOAT_FORMAT)
    print(f"Saved: {OUTPUT_PATH}  ({len(result)} rows, columns: {', '.join(result.columns)})")


if __name__ == "__main__":
    main()
