from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SSD_ROOT = Path("/Volumes/T7 Touch")
INPUT_ROOT = SSD_ROOT / "Google/Parking/3_inference"
OUTPUT_ROOT = SSD_ROOT / "Google/Parking/4_post-processing"

# All geometry processing is done in meters.
METRIC_CRS = "EPSG:6677"   # JGD2011 / Japan Plane Rectangular CS IX (Chiba)
OUTPUT_CRS = "EPSG:4326"

# overlay-cropper (morphology is applied to the full mosaic before cropping)
GROUP_SIZE_FOR_CROP = 22
MORPH_OPEN_ITER = 1
MORPH_CLOSE_ITER = 2

# polygon-merger
MERGE_BUFFER_M = 0.2       # closes sub-pixel gaps at mosaic seams

# polygon-exporter
MIN_AREA_SQM = 11.5        # 国土交通省基準: 5.0m × 2.3m
# MIN_AREA_SQM = 180       # PV
SIMPLIFY_TOL_M = 0.25
REGULARIZE_POLYGONS = True
REGULARIZE_TOL_M = 0.5
OUTPUT_FORMAT = "GPKG"

WORKERS = 4
LOG_INTERVAL = 1000


def _load_module(module_name: str, file_path: Path) -> ModuleType:
	spec = importlib.util.spec_from_file_location(module_name, file_path)
	if spec is None or spec.loader is None:
		raise ImportError(f"Failed to load module spec for: {file_path}")
	module = importlib.util.module_from_spec(spec)
	sys.modules[module_name] = module
	spec.loader.exec_module(module)
	return module


base_dir = Path(__file__).resolve().parent
overlay_cropper = _load_module("overlay_cropper_module", base_dir / "utils" / "overlay-cropper.py")
mask_vectorizer = _load_module("mask_vectorizer_module", base_dir / "utils" / "mask-vectorizer.py")
polygon_merger = _load_module("polygon_merger_module", base_dir / "utils" / "polygon-merger.py")
polygon_exporter = _load_module("polygon_exporter_module", base_dir / "utils" / "polygon-exporter.py")


def run_city(city: str) -> None:
	input_dir = INPUT_ROOT / city
	if not input_dir.exists():
		print(f"skip: input not found: {input_dir}")
		return

	output_gpkg = OUTPUT_ROOT / f"{city}.gpkg"
	if output_gpkg.exists():
		print(f"skip: already processed: {output_gpkg}")
		return

	print(f"[{city}] start")

	# Step 1: morphology on each mosaic, then crop the overlap (in-memory)
	tiles, crop_stats = overlay_cropper.run_overlay_cropping_in_memory(
		input_dir,
		group_size_for_crop=GROUP_SIZE_FOR_CROP,
		morph_open_iter=MORPH_OPEN_ITER,
		morph_close_iter=MORPH_CLOSE_ITER,
		metric_crs=METRIC_CRS,
		workers=WORKERS,
		log_interval=LOG_INTERVAL,
	)
	print(
		f"[{city}] overlay crop done: total={crop_stats['total']}, "
		f"processed={crop_stats['processed']}, too_small={crop_stats['too_small']}, "
		f"crop_range=[{crop_stats['min_crop']}, {crop_stats['max_crop']}]"
	)

	# Step 2: vectorize each tile and project to meters
	gdf = mask_vectorizer.run_vectorization_from_memory(tiles, metric_crs=METRIC_CRS, workers=WORKERS)
	vector_area = gdf.area.sum()

	# Step 3: stitch polygons across mosaic seams
	gdf = polygon_merger.run_merge(gdf, merge_buffer_m=MERGE_BUFFER_M)
	merged_area = gdf.area.sum()

	# Step 4: filter, simplify, regularize, export
	print(f"[{city}] area after each step:")
	raw_area = crop_stats["raw_area_m2"]
	print(f"  {'raw mask':<12}: {raw_area:>14,.1f} m2")
	print(f"  {'morphology':<12}: {crop_stats['morph_area_m2']:>14,.1f} m2")
	print(f"  {'vectorize':<12}: {vector_area:>14,.1f} m2")
	print(f"  {'merge':<12}: {merged_area:>14,.1f} m2")
	export_result = polygon_exporter.run_export(
		gdf,
		output_gpkg,
		min_area_sqm=MIN_AREA_SQM,
		simplify_tol_m=SIMPLIFY_TOL_M,
		regularize=REGULARIZE_POLYGONS,
		regularize_tol_m=REGULARIZE_TOL_M,
		output_crs=OUTPUT_CRS,
		output_format=OUTPUT_FORMAT,
	)
	ratio = export_result["final_area_m2"] / raw_area if raw_area > 0 else float("nan")
	print(f"[{city}] final / raw mask area = {ratio:.4f}")
	print(f"[{city}] finish → {output_gpkg}")


def run_all_cities() -> None:
	if not INPUT_ROOT.exists():
		raise FileNotFoundError(f"Input root not found: {INPUT_ROOT}")

	for city_dir in sorted(INPUT_ROOT.iterdir()):
		if city_dir.is_dir():
			run_city(city_dir.name)


if __name__ == "__main__":
	# CITY に以下のいずれかを設定（"all" or "浦安市".etc）
	CITY = "all"
	if CITY == "all":
		run_all_cities()
	else:
		run_city(CITY)