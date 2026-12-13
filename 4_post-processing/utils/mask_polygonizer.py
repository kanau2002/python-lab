from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.features
import shapely
from rasterio.errors import NotGeoreferencedWarning
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, shape

# shapes() をピクセル座標（恒等変換）で呼ぶと出る警告。座標は後で affine_transform で経緯度にするので問題ない
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning, module="rasterio.features")


def _smooth_polygon(polygon: Polygon, iterations: int, tolerance_px: float):
    """ピクセル座標のポリゴンの階段状の輪郭を、辺の中点でならしてから頂点を間引く。"""
    def smooth_ring(coords) -> np.ndarray:
        points = np.asarray(coords)[:-1]
        for _ in range(iterations):
            points = (points + np.roll(points, -1, axis=0)) / 2
        return np.vstack([points, points[:1]])

    # 各辺を 1 px ごとに区切ってから中点をとる（1 回目で輪郭が内外の画素の中間を通るようになる）
    polygon = shapely.segmentize(polygon, 1.0)
    smoothed = Polygon(smooth_ring(polygon.exterior.coords), [smooth_ring(r.coords) for r in polygon.interiors])
    return shapely.make_valid(shapely.simplify(smoothed, tolerance_px, preserve_topology=True))


def _polygonize_mosaic(
    path: Path,
    smooth_iterations: int,
    simplify_tolerance_px: float,
    min_area_px: float,
) -> dict[str, Any]:
    """モザイクのマスクをポリゴン化し、crop に必要な情報（ファイル名・範囲・解像度）と一緒に返す。

    平滑化はピクセル座標で行い、そのあと経緯度に変換する（EPSG:4326 では経度と緯度で 1 px の度数が違うため）。
    """
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            raise ValueError(f"想定外の座標系 {src.crs}（EPSG:4326 を想定）: {path.name}")
        mask = src.read(1) > 0
        t = src.transform
        bounds = src.bounds
        res = src.res

    polygons = []
    for geom, _ in rasterio.features.shapes(mask.astype(np.uint8), mask=mask):
        smoothed = _smooth_polygon(shape(geom), smooth_iterations, simplify_tolerance_px)
        # 平滑化後の面積が min_area_px 未満のものは、数ピクセルのノイズとして除く
        if smoothed.area < min_area_px:
            continue
        polygons.append(affine_transform(smoothed, [t.a, t.b, t.d, t.e, t.c, t.f]))
    return {"name": path.name, "bounds": bounds, "res": res, "polygons": polygons}


def run_polygonize(
    input_dir: Path,
    workers: int,
    log_interval: int,
    smooth_iterations: int,
    simplify_tolerance_px: float,
    min_area_px: float,
) -> list[dict[str, Any]]:
    """input_dir の全モザイクをポリゴン化して輪郭を平滑化する（座標系は EPSG:4326）。

    平滑化後の面積が min_area_px（px²）未満のポリゴンは除く。
    """
    tif_files = sorted(p for p in input_dir.glob("*.tif") if not p.name.startswith("._"))
    if not tif_files:
        raise FileNotFoundError(f"No tif files found in: {input_dir}")

    total = len(tif_files)
    mosaics = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [
            executor.submit(_polygonize_mosaic, p, smooth_iterations, simplify_tolerance_px, min_area_px)
            for p in tif_files
        ]
        for completed, future in enumerate(as_completed(futures), start=1):
            mosaics.append(future.result())
            if completed % log_interval == 0 or completed == total:
                print(f"Polygonize progress: {completed}/{total}")

    return mosaics
