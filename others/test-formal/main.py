# 駐車場検出モデルの予測マスク（GeoTIFF）を GT ポリゴンと比較し、面積ベースの精度指標を算出するスクリプト。
#
# 処理の流れ:
#   1. 予測マスクを読み込む。マスクは 35×35 タイルのモザイクで、33 タイル刻みのため隣と重なっている。
#      各辺 1 タイル（重なり部分）を除いた範囲だけをポリゴン化して結合し、重なりの二重計上を防ぐ。
#   2. 評価範囲（町域 ∩ 予測マスクの範囲）で GT と予測をクリップし、平面直角座標系で面積を測る。
#   3. TP / FP / FN / TN の面積から IoU・Precision・Recall・F1・Accuracy などを求める。
#
# 予測マスクはモデルの出力（推論時の閾値で二値化済み）をそのまま評価する。
# post-processing のモルフォロジー処理・小面積除去・形状の正則化は行わない。

from __future__ import annotations

import math
import re
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from shapely.geometry import box, shape
from shapely.ops import unary_union

plt.rcParams["font.family"] = "Hiragino Sans"

# =============================
# Parameters
# =============================
BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "r50_imnet_aug-rotation-flip_sche_lr1e-4_s0_20261122_090440_best"
TOWN_NAME = "酒々井町"

BOUNDARY_PATH = BASE_DIR / "input_boundary" / "N03-20250101_12.shp"
GT_PATH = BASE_DIR / "input_ground-truth-polygon" / f"{TOWN_NAME}.shp"
PRED_DIR = BASE_DIR / "input_predicted-mask" / MODEL_NAME / TOWN_NAME
OUTPUT_DIR = BASE_DIR / "output" / MODEL_NAME / TOWN_NAME

PROJ_CRS = 6677      # 平面直角座標系（JGD2011 第9系）。面積はこの座標系で測る
GROUP_SIZE = 22      # モザイク 1 枚の一辺のタイル数（tile-group-mosaicker と同じ）
MARGIN_TILES = 1     # 隣のモザイクと重なっている各辺のタイル数

COLOR_TP = "#00cc00"
COLOR_FP = "#cc0000"
COLOR_FN = "#0055cc"


# =============================
# 予測マスクの読み込み
# =============================
def tile_to_bounds(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    """XYZ タイル番号の範囲（west, south, east, north）を経緯度で返す。tile-group-mosaicker と同じ式。"""
    n = 2.0 ** zoom
    west = x / n * 360.0 - 180.0
    east = (x + 1) / n * 360.0 - 180.0
    north = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return west, south, east, north


def core_box(path: Path, src: rasterio.DatasetReader):
    """モザイクから各辺 MARGIN_TILES タイルの重なりを除いた範囲を、タイル境界に合わせた矩形で返す。

    隣り合うモザイクの矩形は同じタイル番号から計算するので、境界がぴったり一致し、隙間も重なりもできない。
    """
    match = re.search(r"_x(\d+)_y(\d+)\.tif$", path.name)
    if match is None:
        raise ValueError(f"ファイル名からタイル番号を読み取れません: {path.name}")
    base_x, base_y = int(match.group(1)), int(match.group(2))

    tile_width_deg = (src.bounds.right - src.bounds.left) / GROUP_SIZE
    zoom = round(math.log2(360.0 / tile_width_deg))

    # ファイル名のタイル番号と GeoTIFF の範囲が一致しているか確認する（半ピクセルまで許容）
    last = GROUP_SIZE - 1
    west, _, _, north = tile_to_bounds(base_x, base_y, zoom)
    _, south, east, _ = tile_to_bounds(base_x + last, base_y + last, zoom)
    tol_x, tol_y = src.res[0] / 2, src.res[1] / 2
    if (abs(west - src.bounds.left) > tol_x or abs(east - src.bounds.right) > tol_x
            or abs(north - src.bounds.top) > tol_y or abs(south - src.bounds.bottom) > tol_y):
        raise ValueError(f"ファイル名のタイル番号と GeoTIFF の範囲が一致しません: {path.name}")

    first, last = MARGIN_TILES, GROUP_SIZE - 1 - MARGIN_TILES
    west, _, _, north = tile_to_bounds(base_x + first, base_y + first, zoom)
    _, south, east, _ = tile_to_bounds(base_x + last, base_y + last, zoom)
    return box(west, south, east, north)


def load_predicted_mask(pred_dir: Path):
    """予測マスクをポリゴン化して結合し、（予測ポリゴン, 予測マスクの範囲, 枚数）を EPSG:4326 で返す。"""
    tif_paths = sorted(p for p in pred_dir.glob("*.tif") if not p.name.startswith("._"))
    if not tif_paths:
        raise FileNotFoundError(f"予測マスクが見つかりません: {pred_dir}")

    pred_parts = []
    cores = []
    for path in tif_paths:
        with rasterio.open(path) as src:
            if src.crs is None or src.crs.to_epsg() != 4326:
                raise ValueError(f"想定外の座標系 {src.crs}（EPSG:4326 を想定）: {path.name}")
            core = core_box(path, src)
            mask = src.read(1) > 0
            transform = src.transform

        cores.append(core)
        polygons = [
            shape(geom)
            for geom, _ in rasterio.features.shapes(mask.astype(np.uint8), mask=mask, transform=transform)
        ]
        if polygons:
            pred_parts.append(unary_union(polygons).intersection(core))

    return unary_union(pred_parts), unary_union(cores), len(tif_paths)


# =============================
# 指標の計算
# =============================
def safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def compute_area_metrics(gt_geom, pred_geom, region_area: float) -> tuple[dict, dict]:
    """投影座標系のジオメトリから TP / FP / FN を求め、（指標, TP・FP・FN のジオメトリ）を返す。"""
    tp_geom = gt_geom.intersection(pred_geom)
    fp_geom = pred_geom.difference(gt_geom)
    fn_geom = gt_geom.difference(pred_geom)

    tp, fp, fn = tp_geom.area, fp_geom.area, fn_geom.area
    tn = region_area - tp - fp - fn
    gt_total = tp + fn
    pred_total = tp + fp

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    metrics = {
        "IoU": safe_div(tp, tp + fp + fn),
        "Precision": precision,
        "Recall": recall,
        "F1": safe_div(2 * precision * recall, precision + recall),
        "Accuracy": safe_div(tp + tn, region_area),
        "Area_ratio_Pred/GT": safe_div(pred_total, gt_total),
        "GT_total_m2": gt_total,
        "Pred_total_m2": pred_total,
        "TP_m2": tp,
        "FP_m2": fp,
        "FN_m2": fn,
        "TN_m2": tn,
        "Eval_region_m2": region_area,
    }
    geoms = {"TP": tp_geom, "FP": fp_geom, "FN": fn_geom}
    return metrics, geoms


# =============================
# 可視化
# =============================
def plot_map(geoms: dict, region_geom, metrics: dict, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    gpd.GeoSeries([region_geom], crs=PROJ_CRS).boundary.plot(ax=ax, color="gray", linewidth=1.0, zorder=4)
    for key, color in [("TP", COLOR_TP), ("FP", COLOR_FP), ("FN", COLOR_FN)]:
        if not geoms[key].is_empty:
            gpd.GeoSeries([geoms[key]], crs=PROJ_CRS).plot(ax=ax, color=color, zorder=3)

    legend_handles = [
        mpatches.Patch(color=COLOR_TP, label="TP（正検出）"),
        mpatches.Patch(color=COLOR_FP, label="FP（過検出）"),
        mpatches.Patch(color=COLOR_FN, label="FN（未検出）"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=10)
    ax.set_title(
        f"{TOWN_NAME} — 駐車場検出 精度マップ（面積ベース）\n{MODEL_NAME}\n"
        f"IoU={metrics['IoU']:.3f}  Precision={metrics['Precision']:.3f}  "
        f"Recall={metrics['Recall']:.3f}  F1={metrics['F1']:.3f}",
        fontsize=11,
    )
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_area_breakdown(metrics: dict, save_path: Path) -> None:
    """TP / FP / FN の面積割合を帯グラフにする（TP の割合 = IoU）。"""
    union_area = metrics["TP_m2"] + metrics["FP_m2"] + metrics["FN_m2"]
    if union_area <= 0:
        print("  GT・予測ともに面積 0 のため帯グラフは作成しません")
        return

    parts = [
        ("TP", metrics["TP_m2"] / union_area * 100, COLOR_TP),
        ("FP", metrics["FP_m2"] / union_area * 100, COLOR_FP),
        ("FN", metrics["FN_m2"] / union_area * 100, COLOR_FN),
    ]
    fig, ax = plt.subplots(figsize=(8, 0.7))
    left = 0.0
    for label, pct, color in parts:
        ax.barh(0, pct, left=left, color=color, height=0.6)
        if pct >= 5:  # 狭すぎる区間はラベルが重なるので省略
            ax.text(left + pct / 2, 0, f"{label} {pct:.1f}%", ha="center", va="center",
                    fontsize=9, color="white", fontweight="bold")
        left += pct
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("割合 (%)", fontsize=9)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title(f"TP / FP / FN の内訳（IoU = {metrics['IoU']:.4f} = TP の割合）", fontsize=9, pad=6)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================
# Main
# =============================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"モデル: {MODEL_NAME}")
    print(f"対象地域: {TOWN_NAME}")

    # ── 1. データ読み込み ────────────────────────────────────────────────
    print("\nデータを読み込んでいます...")
    boundary = gpd.read_file(BOUNDARY_PATH)
    town = boundary[boundary["N03_004"] == TOWN_NAME].to_crs(epsg=4326)
    if town.empty:
        raise ValueError(f"行政界データに {TOWN_NAME} がありません: {BOUNDARY_PATH}")
    town_geom = town.union_all()

    gt = gpd.read_file(GT_PATH).to_crs(epsg=4326)
    gt_geom = unary_union(gt.geometry.make_valid())

    pred_geom, coverage_geom, n_tiles = load_predicted_mask(PRED_DIR)
    print(f"  GT: {len(gt)} ポリゴン, 予測マスク: {n_tiles} 枚")

    # ── 2. 評価範囲でクリップして投影 ────────────────────────────────────
    # 評価範囲 = 町域 ∩ 予測マスクの範囲。クリップは EPSG:4326 のまま行い、境界の直線をそろえてから投影する
    region_geom = town_geom.intersection(coverage_geom)
    gt_clip = gt_geom.intersection(region_geom)
    pred_clip = pred_geom.intersection(region_geom)

    projected = gpd.GeoSeries([town_geom, region_geom, gt_clip, pred_clip], crs=4326).to_crs(epsg=PROJ_CRS)
    town_p, region_p, gt_p, pred_p = projected.tolist()

    coverage_ratio = region_p.area / town_p.area
    print(f"  町域のうち予測マスクでカバーされている割合: {coverage_ratio * 100:.3f}%")
    if coverage_ratio < 0.999:
        print("  ⚠️ 予測マスクが町域全体をカバーしていません。カバー外は評価から除外されます。")

    # ── 3. 面積ベース指標 ────────────────────────────────────────────────
    print("\n面積ベースの指標を計算中...")
    metrics, geoms = compute_area_metrics(gt_p, pred_p, region_p.area)
    metrics["Coverage_ratio"] = coverage_ratio

    metrics_df = pd.DataFrame({"metric": list(metrics.keys()), "value": list(metrics.values())})
    metrics_df.to_csv(OUTPUT_DIR / "metrics_area.csv", index=False, encoding="utf-8-sig")

    print(f"  GT 総面積  : {metrics['GT_total_m2']:,.1f} m2")
    print(f"  Pred 総面積: {metrics['Pred_total_m2']:,.1f} m2  (Pred/GT = {metrics['Area_ratio_Pred/GT']:.4f})")
    print(f"  TP / FP / FN: {metrics['TP_m2']:,.1f} / {metrics['FP_m2']:,.1f} / {metrics['FN_m2']:,.1f} m2")
    print(f"  IoU      : {metrics['IoU']:.4f}")
    print(f"  Precision: {metrics['Precision']:.4f}")
    print(f"  Recall   : {metrics['Recall']:.4f}")
    print(f"  F1       : {metrics['F1']:.4f}")
    print(f"  Accuracy : {metrics['Accuracy']:.4f}")

    # TP / FP / FN を QGIS 等で確認できるよう保存する
    tp_fp_fn = gpd.GeoDataFrame(
        {"class": list(geoms.keys()), "area_m2": [g.area for g in geoms.values()]},
        geometry=list(geoms.values()),
        crs=f"EPSG:{PROJ_CRS}",
    )
    tp_fp_fn = tp_fp_fn[~tp_fp_fn.geometry.is_empty]
    tp_fp_fn.to_file(OUTPUT_DIR / "tp_fp_fn.gpkg", driver="GPKG")

    # ── 4. 可視化 ────────────────────────────────────────────────────────
    print("\n図を作成中...")
    plot_map(geoms, region_p, metrics, OUTPUT_DIR / "map_comparison.png")
    plot_area_breakdown(metrics, OUTPUT_DIR / "area_breakdown.png")

    print(f"\n✓ 完了。結果の保存先: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
