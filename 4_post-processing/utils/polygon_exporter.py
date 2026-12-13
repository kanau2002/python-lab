from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import shapely


def run_export(polygons: gpd.GeoSeries, output_path: Path) -> dict[str, int]:
    """モザイクの継ぎ目で分かれたポリゴンを結合し、GPKG に書き出す。

    面積は付けない。市町村の gpkg は境界の外にはみ出して隣と重複しているので、
    面積は境界で切り取ったあとの結合ツール（others/gpkgs_to_gpkg）で計算する。
    """
    # 各モザイクの core は境界がぴったり一致するので、単純な union で継ぎ目が消える
    merged = shapely.union_all(polygons.values)
    gdf = (
        gpd.GeoDataFrame(geometry=[merged], crs=polygons.crs)
        .explode(index_parts=False)
        .reset_index(drop=True)
    )
    # core の境界に接しただけの線・点は除く
    gdf = gdf[gdf.geom_type == "Polygon"].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GPKG", layer=output_path.stem)

    return {"polygons": len(gdf)}
