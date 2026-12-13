# モザイクグループ画像を目標解像度（main.py の TARGET_RESOLUTION_M）にダウンサンプルするモジュール。
# tile_group_mosaicker.py が生成した numpy 配列を受け取り、Lanczos リサンプルして GeoTIFF として保存する。

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds


def calculate_target_size(bounds: tuple[float, float, float, float], target_resolution_m: float) -> int:
    west, south, east, north = bounds
    center_lat = (north + south) / 2
    lon_distance = (east - west) * 111320 * math.cos(math.radians(center_lat))
    lat_distance = (north - south) * 110540
    average_ground_distance = (lon_distance + lat_distance) / 2
    return max(1, int(round(average_ground_distance / target_resolution_m)))


def downsample_group_array(
    mosaic_array: np.ndarray,
    bounds: tuple[float, float, float, float],
    output_path: Path,
    target_resolution_m: float,
) -> None:
    west, south, east, north = bounds
    target_size = calculate_target_size(bounds, target_resolution_m)
    src_count = mosaic_array.shape[0]

    # CHW → HWC でPILに渡してLanczosリサンプル後、CHWに戻す
    hwc = mosaic_array.transpose(1, 2, 0)
    mode = {4: "RGBA", 3: "RGB", 1: "L"}.get(src_count, "RGBA")
    img_input = hwc[:, :, 0] if mode == "L" else hwc
    resized_hwc = np.array(
        Image.fromarray(img_input, mode=mode).resize((target_size, target_size), Image.LANCZOS)
    )
    resized = resized_hwc[np.newaxis] if mode == "L" else resized_hwc.transpose(2, 0, 1)

    dst_transform = from_bounds(west, south, east, north, target_size, target_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=target_size,
        width=target_size,
        count=src_count,
        dtype=resized.dtype,
        crs="EPSG:4326",
        transform=dst_transform,
    ) as dst:
        dst.write(resized)
