from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import shapely


def run_export(polygons: gpd.GeoSeries, output_path: Path, metric_crs: str) -> dict[str, float]:
	"""モザイクの継ぎ目で分かれたポリゴンを結合し、面積（area_m2）を付けて GPKG に書き出す。"""
	# 各モザイクの core は境界がぴったり一致するので、単純な union で継ぎ目が消える
	merged = shapely.union_all(polygons.values)
	gdf = (
		gpd.GeoDataFrame(geometry=[merged], crs=polygons.crs)
		.explode(index_parts=False)
		.reset_index(drop=True)
	)
	# core の境界に接しただけの線・点は除く
	gdf = gdf[gdf.geom_type == "Polygon"].reset_index(drop=True)
	gdf["area_m2"] = gdf.to_crs(metric_crs).area

	output_path.parent.mkdir(parents=True, exist_ok=True)
	gdf.to_file(output_path, driver="GPKG", layer=output_path.stem)

	return {"polygons": len(gdf), "area_m2": float(gdf["area_m2"].sum())}
