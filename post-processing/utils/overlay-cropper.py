from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import binary_closing, binary_opening
from shapely.geometry import box


def _calculate_safe_crop_size(height: int, width: int, group_size: int) -> int:
	# For NxN mosaics, crop 1 tile per edge.
	estimated_tile_size = int(round(min(height, width) / group_size))
	safe_limit = min((height - 1) // 2, (width - 1) // 2)
	return max(0, min(estimated_tile_size, safe_limit))


def _pixel_area_m2(src: rasterio.DatasetReader, metric_crs: str) -> float:
	footprint = gpd.GeoSeries([box(*src.bounds)], crs=src.crs).to_crs(metric_crs)
	return float(footprint.area.iloc[0]) / (src.height * src.width)


def _crop_tif_in_memory(
	input_path: Path,
	group_size: int,
	morph_open_iter: int,
	morph_close_iter: int,
	metric_crs: str,
) -> dict[str, Any] | None:
	with rasterio.open(input_path) as src:
		data = src.read(1)
		h, w = data.shape
		crop_size = _calculate_safe_crop_size(h, w, group_size)
		if crop_size <= 0 or h <= crop_size * 2 or w <= crop_size * 2:
			return None

		bounds = src.bounds
		crs = src.crs
		pixel_area = _pixel_area_m2(src, metric_crs)

	raw = data > 0

	# Morphology on the full mosaic, before cropping:
	# edge artifacts stay in the overlap and are cropped away.
	mask = raw
	if morph_open_iter > 0:
		mask = binary_opening(mask, iterations=morph_open_iter)
	if morph_close_iter > 0:
		mask = binary_closing(mask, iterations=morph_close_iter)

	core = (slice(crop_size, h - crop_size), slice(crop_size, w - crop_size))
	cropped = mask[core].astype(np.uint8)
	new_h, new_w = cropped.shape

	pw = (bounds.right - bounds.left) / w
	ph = (bounds.top - bounds.bottom) / h
	transform = from_bounds(
		bounds.left + crop_size * pw,
		bounds.bottom + crop_size * ph,
		bounds.right - crop_size * pw,
		bounds.top - crop_size * ph,
		new_w,
		new_h,
	)

	return {
		"mask": cropped,
		"transform": transform,
		"crs": crs,
		"name": input_path.name,
		"crop_size": crop_size,
		"raw_area_m2": float(raw[core].sum()) * pixel_area,
		"morph_area_m2": float(cropped.sum()) * pixel_area,
	}


def run_overlay_cropping_in_memory(
	input_dir: Path,
	group_size_for_crop: int = 22,
	morph_open_iter: int = 1,
	morph_close_iter: int = 2,
	metric_crs: str = "EPSG:6677",
	workers: int = 4,
	log_interval: int = 1000,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
	if not input_dir.exists() or not input_dir.is_dir():
		raise FileNotFoundError(f"Input directory not found: {input_dir}")

	tif_files = sorted(p for p in input_dir.glob("*.tif") if not p.name.startswith("._"))
	if not tif_files:
		raise FileNotFoundError(f"No tif files found in: {input_dir}")

	total = len(tif_files)
	tiles: list[dict[str, Any]] = []
	too_small = 0
	completed = 0

	with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
		futures = [
			executor.submit(
				_crop_tif_in_memory, p, group_size_for_crop,
				morph_open_iter, morph_close_iter, metric_crs,
			)
			for p in tif_files
		]
		for future in as_completed(futures):
			result = future.result()
			if result is None:
				too_small += 1
			else:
				tiles.append(result)
			completed += 1
			if completed % log_interval == 0 or completed == total:
				print(f"Overlay crop progress: {completed}/{total} (loaded={len(tiles)}, too_small={too_small})")

	tiles.sort(key=lambda t: t["name"])
	crop_sizes = [t["crop_size"] for t in tiles]
	stats = {
		"total": total,
		"processed": len(tiles),
		"too_small": too_small,
		"min_crop": min(crop_sizes, default=0),
		"max_crop": max(crop_sizes, default=0),
		"raw_area_m2": sum(t["raw_area_m2"] for t in tiles),
		"morph_area_m2": sum(t["morph_area_m2"] for t in tiles),
	}
	return tiles, stats