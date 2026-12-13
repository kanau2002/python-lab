# 衛星画像の前処理パイプラインのエントリポイント。
# 各都市のタイル群を tile-group-mosaicker.py でモザイク合成し、
# group-downsampler.py でダウンサンプルして OUTPUT_ROOT/<市町村>/ に保存する。

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType


# 処理する地域（"all" or "浦安市".etc）
CITY = "all"

HDD_ROOT = Path("/Volumes/HDPH-UTV")
SSD_ROOT = Path("/Volumes/T7 Touch")
INPUT_ROOT = HDD_ROOT / "Google/1_google-satellite-image"
OUTPUT_ROOT = SSD_ROOT / "Google/2_pre-processing"

# 35×35 タイルのモザイクを 33 タイル刻みで並べる（隣のモザイクと各辺 1 タイルずつ重なる）
GROUP_SIZE = 35
STEP_SIZE = GROUP_SIZE - 2
TARGET_RESOLUTION_M = 0.2   # ダウンサンプル後の解像度（m/px）

TILE_READ_WORKERS = 32
LOG_INTERVAL = 10


def _load_module(module_name: str, file_path: Path) -> ModuleType:
	spec = importlib.util.spec_from_file_location(module_name, file_path)
	if spec is None or spec.loader is None:
		raise ImportError(f"Failed to load module spec for: {file_path}")
	module = importlib.util.module_from_spec(spec)
	sys.modules[module_name] = module
	spec.loader.exec_module(module)
	return module


base_dir = Path(__file__).resolve().parent
group_mosaicker = _load_module("tile_group_mosaicker_module", base_dir / "utils" / "tile-group-mosaicker.py")
group_downsampler = _load_module("group_downsampler_module", base_dir / "utils" / "group-downsampler.py")


def run_city(city: str) -> None:
	input_dir = INPUT_ROOT / city
	if not input_dir.exists():
		print(f"skip: input not found: {input_dir}")
		return

	mosaic_group_dir = OUTPUT_ROOT / city

	if mosaic_group_dir.exists() and any(mosaic_group_dir.iterdir()):
		print(f"skip: already processed: {city}")
		return

	mosaic_group_dir.mkdir(parents=True, exist_ok=True)
	print(f"start city: {city}")

	created = 0
	t0 = time.perf_counter()

	mosaic_groups = group_mosaicker.iter_mosaic_groups(
		input_dir,
		group_size=GROUP_SIZE,
		step_size=STEP_SIZE,
		workers=TILE_READ_WORKERS,
		log_interval=LOG_INTERVAL,
	)
	for mosaic_array, bounds, group_id, base_x, base_y in mosaic_groups:
		output_path = mosaic_group_dir / f"mosaic_group_{group_id:03d}_x{base_x}_y{base_y}.tif"
		group_downsampler.downsample_group_array(
			mosaic_array, bounds, output_path, target_resolution_m=TARGET_RESOLUTION_M
		)
		created += 1
		print(f"  saved group_{group_id:03d} (total saved: {created}, elapsed: {time.perf_counter() - t0:.1f}s)")
		del mosaic_array

	print(f"finish city: {city}, created={created}, total: {time.perf_counter() - t0:.1f}s")


def run_all_cities() -> None:
	if not INPUT_ROOT.exists():
		raise FileNotFoundError(f"Input root not found: {INPUT_ROOT}")

	for city_dir in sorted(INPUT_ROOT.iterdir()):
		if city_dir.is_dir() and "_downloading" not in city_dir.name:
			run_city(city_dir.name)


if __name__ == "__main__":
	if CITY == "all":
		run_all_cities()
	else:
		run_city(CITY)
