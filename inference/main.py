# GeoTIFF の駐車場検出を一括推論するスクリプト（Google Colab 版からのローカル移植）。
# 学習コード（Epoch.ipynb v3）で保存したモデル（smp の U-Net + PadToMultiple）を使い、
# <SSD>/pre-processing/<地域名>/*.tif を推論して <SSD>/predicted-mask/<地域名>/*.tif に二値マスクとして保存する。
# 【P1】などの記号は、Colab 版のレビュー反映箇所の項目 ID。

from __future__ import annotations

import os

# MPS 未対応の演算があれば CPU に逃がす（torch の import より前に設定する必要がある）
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import json
import warnings
from pathlib import Path

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =============================
# Parameters
# =============================
# 処理する地域（"all" or "浦安市".etc）
CITY = "all"

BASE_DIR = Path(__file__).resolve().parent

# 【P2】models フォルダ内のモデルのファイル名で指定する
MODEL_NAME = "r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_20261122_090440_best.pth"
# MODEL_NAME = "PV_r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_20261206_135409_best.pth"	# PV
ENCODER_NAME = "resnet50"   # 【P1】学習時と同じエンコーダ（違うと読み込み時にエラーで止まる）

MODEL_FILE = BASE_DIR / "models" / MODEL_NAME

SSD_ROOT = Path("/Volumes/T7 Touch")
INPUT_ROOT = SSD_ROOT / "Google/2_pre-processing"
OUTPUT_ROOT = SSD_ROOT / "Google/Parking/3_inference"
# OUTPUT_ROOT = SSD_ROOT / "Google/PV/3_inference"	# PV

IMAGE_PATTERN = "*.tif"
CONFIDENCE_THRESHOLD = 0.5
PAD_MULTIPLE = 32           # 【P1】学習時と同じ

# 学習時と同じ ImageNet 正規化
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def get_device() -> torch.device:
	if torch.backends.mps.is_available():
		return torch.device("mps")
	if torch.cuda.is_available():
		return torch.device("cuda")
	return torch.device("cpu")


# =============================
# Load GeoTIFF
# =============================
def load_geotiff(path: Path) -> tuple[np.ndarray, dict]:
	with rasterio.open(path) as src:
		data = src.read()           # (C, H, W)
		meta = src.meta.copy()

	if data.shape[0] < 3:
		raise ValueError(f"RGBチャンネル不足: {path}")
	if data.dtype != np.uint8:      # 【P3】uint16やfloatを黙って uint8 に変換しない
		raise ValueError(f"想定外のデータ型 {data.dtype}（uint8を想定）: {path}")

	return data[:3], meta           # (3, H, W) uint8


# =============================
# Preprocess
# =============================
def preprocess(rgb: np.ndarray) -> torch.Tensor:
	tensor = torch.from_numpy(rgb).float() / 255.0     # (3, H, W)、0〜1
	return normalize(tensor)


# =============================
# Model Definition【P1】
# =============================
class PadToMultiple(nn.Module):
	"""学習時と同じラッパー：multiple の倍数に反射パディングし、出力を元のサイズに切り戻す"""
	def __init__(self, model: nn.Module, multiple: int):
		super().__init__()
		self.model = model
		self.multiple = multiple

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		h, w = x.shape[-2:]
		ph = (self.multiple - h % self.multiple) % self.multiple
		pw = (self.multiple - w % self.multiple) % self.multiple
		top, left = ph // 2, pw // 2
		x = F.pad(x, (left, pw - left, top, ph - top), mode="reflect")
		return self.model(x)[..., top:top + h, left:left + w]


def load_model(model_file: Path, device: torch.device) -> nn.Module:
	if not model_file.exists():
		raise FileNotFoundError(
			f"モデルファイルが見つかりません: {model_file}\n"
			f"学習済みモデル（.pth）を {model_file.parent} に置いてください。"
		)

	print(f"モデル読み込み中...（U-Net, encoder={ENCODER_NAME}）")
	base_model = smp.Unet(encoder_name=ENCODER_NAME, encoder_weights=None, in_channels=3, classes=1)
	model = PadToMultiple(base_model, PAD_MULTIPLE)
	state_dict = torch.load(model_file, map_location="cpu", weights_only=True)
	model.load_state_dict(state_dict)
	model.to(device).eval()
	print("モデル読み込み完了")
	return model


# =============================
# Prediction
# =============================
@torch.no_grad()
def predict(model: nn.Module, rgb: np.ndarray, device: torch.device) -> np.ndarray:
	tensor = preprocess(rgb).unsqueeze(0).to(device)
	# 【P6】autocast は CUDA のときだけ。MPS / CPU は学習時と数値をそろえるため fp32 のまま
	with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
		logits = model(tensor)
	return torch.sigmoid(logits.float()).squeeze().cpu().numpy()   # (H, W)、0〜1


# =============================
# Save GeoTIFF
# =============================
def save_mask(mask: np.ndarray, meta: dict, save_path: Path) -> None:
	meta = meta.copy()
	meta.update({"count": 1, "dtype": "uint8", "nodata": 0, "compress": "lzw"})   # 【P7】圧縮
	with rasterio.open(save_path, "w", **meta) as dst:
		dst.write(mask.astype(np.uint8), 1)


# =============================
# Batch Processing（地域ごとにループ）
# =============================
def run(model_file: Path, input_root: Path, output_root: Path, regions: list[str]) -> list[str]:
	device = get_device()

	print("=" * 60)
	print("GeoTIFF Parking Detection Batch Inference")
	print(f"Device: {device}")
	print(f"Model : {model_file.name}")
	print("=" * 60)

	# 出力フォルダがあり中身もある地域は処理済みとして飛ばす
	# （途中で中断した地域は、その出力フォルダを手動で削除してから再実行する）
	skipped_regions = []
	pending_regions = []
	for region in regions:
		output_dir = output_root / region
		if output_dir.exists() and any(output_dir.iterdir()):
			print(f"skip: already processed: {region}")
			skipped_regions.append(region)
		else:
			pending_regions.append(region)

	if not pending_regions:
		print(f"\n全地域 処理済み（{len(skipped_regions)}地域をスキップ）")
		return []

	print(f"\n処理対象: {len(pending_regions)}地域 / 処理済みスキップ: {len(skipped_regions)}地域")

	model = load_model(model_file, device)

	output_root.mkdir(parents=True, exist_ok=True)
	with open(output_root / "inference_config.json", "w") as f:   # 【P5】どのモデル・閾値で推論したかを記録
		json.dump({"MODEL_NAME": model_file.name, "ENCODER_NAME": ENCODER_NAME,
				   "CONFIDENCE_THRESHOLD": CONFIDENCE_THRESHOLD, "REGION_LIST": regions,
				   "INPUT_ROOT": str(input_root)}, f, indent=2, ensure_ascii=False)

	failed_regions = []
	for region in pending_regions:
		input_dir = input_root / region
		output_dir = output_root / region
		image_files = sorted(input_dir.glob(IMAGE_PATTERN))

		if not image_files:                      # 【P4】1地域の失敗で全体を止めない
			print(f"⚠️ TIF画像が見つかりません（スキップ）: {region}")
			failed_regions.append(region)
			continue

		output_dir.mkdir(parents=True, exist_ok=True)
		print(f"\n地域: {region}（{len(image_files)}枚）")

		for image_path in tqdm(image_files):
			rgb, meta = load_geotiff(image_path)
			prob = predict(model, rgb, device)
			binary = (prob > CONFIDENCE_THRESHOLD).astype(np.uint8)
			save_mask(binary, meta, output_dir / f"{image_path.stem}.tif")

		print(f"{region} 処理完了")

	print("\n全地域 処理完了")
	if skipped_regions:
		print(f"処理済みのためスキップした地域（{len(skipped_regions)}）: {skipped_regions}")
	if failed_regions:
		print(f"⚠️ TIF画像が無くスキップした地域: {failed_regions}")

	del model
	if device.type == "mps":
		torch.mps.empty_cache()
	return failed_regions


def run_city(city: str) -> None:
	run(MODEL_FILE, INPUT_ROOT, OUTPUT_ROOT, [city])


def run_all_cities() -> None:
	if not INPUT_ROOT.exists():
		raise FileNotFoundError(f"Input root not found: {INPUT_ROOT}")

	cities = [d.name for d in sorted(INPUT_ROOT.iterdir()) if d.is_dir()]
	run(MODEL_FILE, INPUT_ROOT, OUTPUT_ROOT, cities)


if __name__ == "__main__":
	if CITY == "all":
		run_all_cities()
	else:
		run_city(CITY)
