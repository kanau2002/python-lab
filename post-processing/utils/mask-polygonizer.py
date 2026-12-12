from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.features
from shapely.geometry import shape


def _polygonize_mosaic(path: Path) -> dict[str, Any]:
	"""モザイクのマスクをポリゴン化し、crop に必要な情報（ファイル名・範囲・解像度）と一緒に返す。"""
	with rasterio.open(path) as src:
		if src.crs is None or src.crs.to_epsg() != 4326:
			raise ValueError(f"想定外の座標系 {src.crs}（EPSG:4326 を想定）: {path.name}")
		mask = src.read(1) > 0
		transform = src.transform
		bounds = src.bounds
		res = src.res

	polygons = [
		shape(geom)
		for geom, _ in rasterio.features.shapes(mask.astype(np.uint8), mask=mask, transform=transform)
	]
	return {"name": path.name, "bounds": bounds, "res": res, "polygons": polygons}


def run_polygonize(input_dir: Path, workers: int, log_interval: int) -> list[dict[str, Any]]:
	"""input_dir の全モザイクをポリゴン化する（座標系は EPSG:4326）。"""
	tif_files = sorted(p for p in input_dir.glob("*.tif") if not p.name.startswith("._"))
	if not tif_files:
		raise FileNotFoundError(f"No tif files found in: {input_dir}")

	total = len(tif_files)
	mosaics = []
	with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
		futures = [executor.submit(_polygonize_mosaic, p) for p in tif_files]
		for completed, future in enumerate(as_completed(futures), start=1):
			mosaics.append(future.result())
			if completed % log_interval == 0 or completed == total:
				print(f"Polygonize progress: {completed}/{total}")

	return mosaics
