from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import geopandas as gpd
import rasterio.features
from shapely.geometry import shape


def _vectorize_tile(tile: dict[str, Any]) -> list:
    return [
        shape(geom)
        for geom, val in rasterio.features.shapes(tile["mask"], transform=tile["transform"])
        if val == 1
    ]


def run_vectorization_from_memory(
    tiles: list[dict[str, Any]],
    metric_crs: str = "EPSG:6677",
    workers: int = 4,
) -> gpd.GeoDataFrame:
    if not tiles:
        return gpd.GeoDataFrame(geometry=[], crs=metric_crs)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        per_tile = list(executor.map(_vectorize_tile, tiles))

    geometries = [g for geoms in per_tile for g in geoms]
    gdf = gpd.GeoDataFrame(geometry=geometries, crs=tiles[0]["crs"]).to_crs(metric_crs)

    print(f"Vectorization done: {len(tiles)} tiles, {len(gdf)} raw polygons")
    return gdf