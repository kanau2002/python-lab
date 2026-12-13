from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

# 処理する地域（"all" or "浦安市".etc）
CITY = "all"
# 処理する対象（"Parking" or "PV"）。入力・出力のフォルダがこれで切り替わる
TARGET = "Parking"

SSD_ROOT = Path("/Volumes/T7 Touch")
INPUT_ROOT = SSD_ROOT / f"Google/{TARGET}/3_inference"
OUTPUT_ROOT = SSD_ROOT / f"Google/{TARGET}/4_post-processing"

# モザイクは 35×35 タイルを 33 タイル刻みで並べているので、各辺 1 タイルを除いて 33×33 にする
GROUP_SIZE = 35
MARGIN_TILES = 1

# 輪郭の平滑化（ピクセル単位）。階段状の輪郭を辺の中点で SMOOTH_ITERATIONS 回ならし、
# SIMPLIFY_TOLERANCE_PX px 以内のずれに収まる頂点を間引く
SMOOTH_ITERATIONS = 6
SIMPLIFY_TOLERANCE_PX = 1.0
MIN_AREA_PX = 25   # 平滑化後の面積がこれ未満（px²）のポリゴンはノイズとして除く。1 px ≈ 0.2 m 四方なので約 1 m²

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
mask_polygonizer = _load_module("mask_polygonizer_module", base_dir / "utils" / "mask-polygonizer.py")
overlay_cropper = _load_module("overlay_cropper_module", base_dir / "utils" / "overlay-cropper.py")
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

	# Step 1: polygonize each mosaic
	mosaics = mask_polygonizer.run_polygonize(
		input_dir,
		workers=WORKERS,
		log_interval=LOG_INTERVAL,
		smooth_iterations=SMOOTH_ITERATIONS,
		simplify_tolerance_px=SIMPLIFY_TOLERANCE_PX,
		min_area_px=MIN_AREA_PX,
	)

	# Step 2: crop the overlap (35×35 → 33×33 tiles)
	polygons = overlay_cropper.run_crop(mosaics, group_size=GROUP_SIZE, margin_tiles=MARGIN_TILES)

	# Step 3: merge polygons across mosaic seams and export
	result = polygon_exporter.run_export(polygons, output_gpkg)
	print(f"[{city}] {result['polygons']} polygons")
	print(f"[{city}] finish → {output_gpkg}")


def run_all_cities() -> None:
	if not INPUT_ROOT.exists():
		raise FileNotFoundError(f"Input root not found: {INPUT_ROOT}")

	for city_dir in sorted(INPUT_ROOT.iterdir()):
		if city_dir.is_dir():
			run_city(city_dir.name)


if __name__ == "__main__":
	if CITY == "all":
		run_all_cities()
	else:
		run_city(CITY)
