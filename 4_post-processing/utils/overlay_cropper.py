from __future__ import annotations

import math
import re
from typing import Any

import geopandas as gpd
import shapely
from rasterio.coords import BoundingBox
from shapely.geometry import box


def _tile_to_bounds(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    """XYZ タイル番号の範囲（west, south, east, north）を経緯度で返す。tile_group_mosaicker と同じ式。"""
    n = 2.0 ** zoom
    west = x / n * 360.0 - 180.0
    east = (x + 1) / n * 360.0 - 180.0
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return west, south, east, north


def _core_box(
    name: str,
    bounds: BoundingBox,
    res: tuple[float, float],
    group_size: int,
    margin_tiles: int,
):
    """モザイクから各辺 margin_tiles タイルの重なりを除いた範囲を、タイル境界に合わせた矩形で返す。

    隣り合うモザイクの矩形は同じタイル番号から計算するので、境界がぴったり一致し、隙間も重なりもできない。
    """
    match = re.search(r"_x(\d+)_y(\d+)\.tif$", name)
    if match is None:
        raise ValueError(f"ファイル名からタイル番号を読み取れません: {name}")
    base_x, base_y = int(match.group(1)), int(match.group(2))

    tile_width_deg = (bounds.right - bounds.left) / group_size
    zoom = round(math.log2(360.0 / tile_width_deg))

    # ファイル名のタイル番号と GeoTIFF の範囲が一致しているか確認する（半ピクセルまで許容）
    last = group_size - 1
    west, _, _, north = _tile_to_bounds(base_x, base_y, zoom)
    _, south, east, _ = _tile_to_bounds(base_x + last, base_y + last, zoom)
    tol_x, tol_y = res[0] / 2, res[1] / 2
    if (abs(west - bounds.left) > tol_x or abs(east - bounds.right) > tol_x
            or abs(north - bounds.top) > tol_y or abs(south - bounds.bottom) > tol_y):
        raise ValueError(f"ファイル名のタイル番号と GeoTIFF の範囲が一致しません: {name}")

    first, last = margin_tiles, group_size - 1 - margin_tiles
    west, _, _, north = _tile_to_bounds(base_x + first, base_y + first, zoom)
    _, south, east, _ = _tile_to_bounds(base_x + last, base_y + last, zoom)
    return box(west, south, east, north)


def run_crop(mosaics: list[dict[str, Any]], group_size: int, margin_tiles: int) -> gpd.GeoSeries:
    """各モザイクのポリゴンを、隣との重なりを除いた範囲（core）で切り取り、EPSG:4326 の GeoSeries で返す。"""
    geometries = []
    for mosaic in mosaics:
        core = _core_box(mosaic["name"], mosaic["bounds"], mosaic["res"], group_size, margin_tiles)
        if not mosaic["polygons"]:
            continue
        clipped = shapely.intersection(mosaic["polygons"], core)
        geometries.extend(g for g in clipped if not g.is_empty)

    print(f"Crop done: {len(mosaics)} mosaics, {len(geometries)} polygons")
    return gpd.GeoSeries(geometries, crs="EPSG:4326")
