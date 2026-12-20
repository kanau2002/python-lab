# gpkgs_to_gpkg の出力 gpkg（input/ の 駐車場.gpkg・PV.gpkg）と、市町村ごとの人口・乗用車数
# （input/other_data.csv、data-formatter_chiba の出力）から、論文用の図を作る。
# 図ごとに output/<名前>.png（300 dpi）を作る:
#   pv_area_with_carports      : 全車室にソーラーカーポートを載せたときの PV 面積（横棒）
#   map_parking_share          : 市町村別の 駐車場面積 / 行政面積（地図）
#   map_pv_share               : 市町村別の PV 面積 / 行政面積（地図）
#   map_parking_pv_ratio       : 市町村別の 駐車場面積 / PV 面積（地図）
#   municipality_parking_area  : 市町村別の駐車場面積（大きい順の縦棒）
#   municipality_pv_area       : 市町村別の PV 面積（大きい順の縦棒）
#   scatter_parking_vs_pv      : 市町村ごとの PV 面積と駐車場面積（散布図）
#   scatter_population_vs_parking : 市町村ごとの人口と駐車場面積（散布図・回帰直線）
#   scatter_car_vs_parking        : 市町村ごとの乗用車数と駐車場面積（散布図・回帰直線）
#   mesh_parking_area          : 1 km メッシュ別の駐車場面積（地図）
#   mesh_pv_area               : 1 km メッシュ別の PV 面積（地図）
# 市町村別の値は municipalities レイヤー（地域ごとに 1 行の集計）、メッシュ別の値は all レイヤー（ポリゴンごと）から作る。
# 面積はすべて gpkgs_to_gpkg が付けた測地線面積（area_m2）。

import math
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_hex
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

base = Path(__file__).parent
INPUT_DIR = base / "input"
OUTPUT_DIR = base / "output"
PARKING_GPKG = INPUT_DIR / "駐車場.gpkg"
PV_GPKG = INPUT_DIR / "PV.gpkg"
OTHER_DATA_CSV = INPUT_DIR / "other_data.csv"   # data-formatter_chiba の出力（列: region, car, population）

MUNICIPALITIES_LAYER = "municipalities"   # gpkgs_to_gpkg の MUNICIPALITIES_LAYER
ALL_LAYER = "all"                         # gpkgs_to_gpkg の ALL_LAYER
GEOGRAPHIC_CRS = "EPSG:4326"
METRIC_CRS = "EPSG:6677"                  # 平面直角座標系 IX 系（千葉県）。重心の計算と地図の描画に使う
M2_PER_KM2 = 1_000_000

# 1 km メッシュ = JIS 第 3 次地域メッシュ（緯度 30″ × 経度 45″）。ポリゴンの重心が入るメッシュに面積を足す
MESH_LAT_DIV = 120   # 1 度あたりのメッシュ数（緯度方向、30″）
MESH_LON_DIV = 80    # 1 度あたりのメッシュ数（経度方向、45″）

FORMATS = ["png"]   # "pdf" も足せる
DPI = 300

# 文字
FONT_FAMILY = "Hiragino Sans"   # macOS の日本語フォント
FONT_SIZE = 7.5                 # 目盛り・注記の文字の大きさ（pt）
NAME_FONT_SIZE = 6.5            # 棒グラフの市町村名の文字の大きさ（pt）
LEGEND_FONT_SIZE = 6.5
TEXT_COLOR = "#222222"
SUB_TEXT_COLOR = "#666666"
NAME_COLOR = "#555555"          # 棒グラフの市町村名（本文の文字より少し薄く）
GRID_COLOR = "#e6e6e6"
AXIS_COLOR = "#bbbbbb"
OUTLINE_COLOR = "#9a9a9a"       # 地図の県の外周

# 色（QGIS と同じく駐車場は赤系、PV は黄系。市町村別の駐車場の棒グラフだけ青）
PARKING_COLOR = "#d62a1a"
PV_COLOR = "#d9a700"
PARKING_BAR_COLOR = "#4472C4"
PV_BAR_COLOR = "#d9a700"
PARKING_RAMP = ["#fdeceb", "#f6b3aa", "#ea6a58", "#d62a1a", "#8f1307"]   # 地図の段階色（薄い → 濃い）
PV_RAMP = ["#fdf7dc", "#f6e08a", "#ebc531", "#d9a700", "#8a6a00"]
MESH_ZERO_COLOR = "#f4f4f4"     # メッシュ内の面積が 0

# 図の大きさ（幅, 高さ、インチ）。幅 6.3 インチ ≒ 16 cm（A4 の本文幅）
SUMMARY_FIG_SIZE_IN = (6.3, 1.5)
BAR_FIG_SIZE_IN = (6.3, 2.8)
MUNI_MAP_FIG_SIZE_IN = (3.1, 3.9)   # 市町村の地図（凡例は下のカラーバー）
MESH_MAP_FIG_SIZE_IN = (3.3, 3.6)   # メッシュの地図（凡例は右下）
MESH_MAP_RIGHT_MARGIN = 0.25        # メッシュの地図の右に足す余白（地図の幅に対する割合）。凡例を陸地に重ねないため
SCATTER_FIG_SIZE_IN = (3.4, 3.3)

# 全車室に載せたときの横棒: 横軸の最大 = 合計 × この倍率（右に合計のラベルを置く余白）
SUMMARY_X_HEADROOM = 1.35

# 市町村の地図: 区分の境目（両端を含む。カラーバーの目盛りになる）
SHARE_BOUNDS_PCT = [0, 0.1, 0.25, 0.5, 1, 2, 4]                             # 面積 / 行政面積（%）
RATIO_BOUNDS = [1 / 16, 1 / 4, 1 / 2, 2 ** -0.5, 2 ** 0.5, 2, 4, 16]        # 駐車場面積 / PV 面積
RATIO_TICK_LABELS = ["1/16", "1/4", "1/2", "0.7", "1.4", "2", "4", "16"]
RATIO_COLORS = ["#8a6a00", "#d9a700", "#f2dc8c", "#ececec", "#f3b0a6", "#d62a1a", "#8f1307"]
RATIO_MAP_LABELS = ["浦安市", "松戸市", "千葉市", "市原市", "香取市", "勝浦市"]   # 比の地図に名前を書く市町村

# 市町村別の縦棒
BAR_WIDTH = 0.72          # 1 = 隣の棒とすき間なし

# 散布図
SCATTER_LOG_SCALE = False      # True で両対数（小さい市町村も広がって見えるが、目盛りが読みにくい）
# 名前を書く市町村と、名前の左端の位置（km2、普通の軸のとき）。点から離れた名前は細い線で点と結ぶ。
# 対数の軸では位置は使わず、点の右下に書く
SCATTER_LABEL_POSITIONS = {
    "千葉市": (2.25, 4.55), "市原市": (3.05, 1.72), "成田市": (1.40, 1.30), "野田市": (1.40, 0.94),
    "君津市": (1.32, 0.60), "香取市": (1.58, 0.33), "富津市": (1.45, 0.08), "木更津市": (0.75, 1.47),
    "船橋市": (0.25, 1.95), "柏市": (0.82, 1.70), "松戸市": (0.02, 1.55), "市川市": (0.56, 0.98),
}
SCATTER_LEADER_MIN_KM2 = 0.15  # 点と名前がこれ以上離れていたら線で結ぶ

# 人口・乗用車数と駐車場面積の散布図（回帰直線つき）。上の図とは別に、matplotlib の標準に近い見た目で描く
REGRESSION_FIG_SIZE_IN = (4.5, 4.5)
REGRESSION_TICK_FONT_SIZE = 10      # 目盛りの文字（pt）
REGRESSION_NOTE_FONT_SIZE = 9       # 市町村名と、n・r・RMSE の枠の文字（pt）
REGRESSION_POINT_COLOR = "#1f77b4"  # matplotlib の標準の青
REGRESSION_LINE_COLOR = "gray"
REGRESSION_NAME_COLOR = "dimgray"
REGRESSION_OUTLIER_SIGMA = 2.0      # 残差の絶対値が「残差の標準偏差 × この倍率」を超える市町村に名前を書く
POPULATION_TICK_STEP = 200_000      # 人口の横軸の目盛りの間隔（20 万）
CAR_TICK_STEP = 50_000              # 乗用車数の横軸の目盛りの間隔（5 万）

# メッシュの地図: 区分の境目（m²、メッシュ 1 個 ≒ 1 km² なので 10,000 m² ≒ 1%）
MESH_THRESHOLDS_M2 = [2_000, 5_000, 10_000, 20_000, 40_000]


# ---------- 読み込み・集計 ----------

def read_municipalities(parking_path: Path, pv_path: Path, layer: str, m2_per_km2: float, crs: str) -> gpd.GeoDataFrame:
    """駐車場と PV の municipalities レイヤーを読み、市町村ごとに行政面積・駐車場面積・PV 面積（km2）を並べる。

    gpkgs_to_gpkg の列名は parking_area_m2 だが、中身はその gpkg のポリゴンの総面積（PV.gpkg なら PV）。
    データのない市町村（NULL）は 0 と区別できないまま図にすると誤解を招くので、止める。
    """
    tables = {}
    for name, path in [("parking", parking_path), ("pv", pv_path)]:
        gdf = gpd.read_file(path, layer=layer)
        missing = gdf.loc[gdf["parking_area_m2"].isna(), "municipality"].tolist()
        if missing:
            raise ValueError(f"{path.name}: 面積が NULL の市町村があります: {', '.join(missing)}")
        if gdf["municipality"].duplicated().any():
            raise ValueError(f"{path.name}: 同じ名前の市町村が複数あります（複数の都道府県が混ざっている可能性）")
        tables[name] = gdf.set_index("municipality")

    parking, pv = tables["parking"], tables["pv"]
    if set(parking.index) != set(pv.index):
        raise ValueError("駐車場と PV で市町村の顔ぶれが違います")
    pv = pv.loc[parking.index]
    if not np.allclose(parking["area_m2"], pv["area_m2"]):
        raise ValueError("駐車場と PV で行政面積が違います（境界データが違う可能性があります）")

    return gpd.GeoDataFrame(
        {
            "area_km2": parking["area_m2"] / m2_per_km2,
            "parking_km2": parking["parking_area_m2"] / m2_per_km2,
            "pv_km2": pv["parking_area_m2"] / m2_per_km2,
        },
        geometry=parking.geometry.values,
        index=parking.index,
        crs=parking.crs,
    ).to_crs(crs)


def read_other_data(csv_path: Path, municipalities: pd.Index) -> pd.DataFrame:
    """市町村ごとの人口・乗用車数（列: car, population）を、municipalities と同じ順に並べて返す。

    市町村の顔ぶれが gpkg と違うと、点が抜けたまま回帰してしまうので止める。
    """
    df = pd.read_csv(csv_path)
    if df["region"].duplicated().any():
        raise ValueError(f"{csv_path.name}: 同じ名前の市町村が複数あります")
    df = df.set_index("region")
    missing, extra = municipalities.difference(df.index), df.index.difference(municipalities)
    if len(missing) or len(extra):
        raise ValueError(
            f"{csv_path.name}: gpkg と市町村の顔ぶれが違います（csv にない: {', '.join(missing) or 'なし'}、"
            f"gpkg にない: {', '.join(extra) or 'なし'}）"
        )
    if df[["car", "population"]].isna().any().any():
        raise ValueError(f"{csv_path.name}: 人口か乗用車数が空の市町村があります")
    return df.loc[municipalities, ["car", "population"]]


def read_centroids(gpkg_path: Path, layer: str, metric_crs: str, geographic_crs: str) -> pd.DataFrame:
    """ポリゴンごとの重心の経緯度と面積（m2）を返す。重心は平面直角座標系で求めてから経緯度に戻す。"""
    gdf = gpd.read_file(gpkg_path, layer=layer, columns=["area_m2"])
    centroids = gdf.geometry.to_crs(metric_crs).centroid.to_crs(geographic_crs)
    return pd.DataFrame({"lon": centroids.x.values, "lat": centroids.y.values, "area_m2": gdf["area_m2"].values})


def make_mesh_cells(region: shapely.Geometry, lat_div: int, lon_div: int, crs: str) -> gpd.GeoDataFrame:
    """region（経緯度）にかかる地域メッシュを作る。i, j は 緯度 × lat_div、経度 × lon_div の整数部。"""
    min_lon, min_lat, max_lon, max_lat = region.bounds
    i = np.arange(math.floor(min_lat * lat_div), math.floor(max_lat * lat_div) + 1)
    j = np.arange(math.floor(min_lon * lon_div), math.floor(max_lon * lon_div) + 1)
    ii, jj = (a.ravel() for a in np.meshgrid(i, j, indexing="ij"))
    cells = gpd.GeoDataFrame(
        {"i": ii, "j": jj},
        geometry=shapely.box(jj / lon_div, ii / lat_div, (jj + 1) / lon_div, (ii + 1) / lat_div),
        crs=crs,
    )
    return cells[cells.intersects(region)].reset_index(drop=True)


def sum_by_mesh(cells: gpd.GeoDataFrame, centroids: pd.DataFrame, lat_div: int, lon_div: int) -> np.ndarray:
    """重心が入るメッシュごとに面積（m2）を足す。重心がどのメッシュにも入らないポリゴンがあれば止める。"""
    keys = pd.MultiIndex.from_arrays([
        np.floor(centroids["lat"].values * lat_div).astype(int),
        np.floor(centroids["lon"].values * lon_div).astype(int),
    ])
    sums = pd.Series(centroids["area_m2"].values, index=keys).groupby(level=[0, 1]).sum()
    cell_keys = pd.MultiIndex.from_arrays([cells["i"].values, cells["j"].values])
    outside = sums.index.difference(cell_keys)
    if len(outside):
        raise ValueError(f"重心がメッシュの外にあるポリゴンがあります（{len(outside)} メッシュ分）")
    return sums.reindex(cell_keys, fill_value=0).values


# ---------- 区分と色 ----------

def ramp_colors(anchors: list[str], n: int, start: float) -> list[str]:
    """anchors（薄い → 濃い）をつないだ色の並びから、n 段階の色を取り出す。start は最も薄い段階の位置（0〜1）。"""
    cmap = LinearSegmentedColormap.from_list("ramp", anchors)
    return [to_hex(cmap(v)) for v in np.linspace(start, 1, n)]


def range_labels(thresholds: list[float], fmt, unit: str) -> list[str]:
    """境目から「a 未満」「a–b」「b 以上」の区分名を作る。"""
    labels = [f"{fmt(thresholds[0])}{unit} 未満"]
    labels += [f"{fmt(a)}–{fmt(b)}{unit}" for a, b in zip(thresholds[:-1], thresholds[1:])]
    labels.append(f"{fmt(thresholds[-1])}{unit} 以上")
    return labels


# ---------- 描画 ----------

def plot_summary_bar(
    pv_km2: float,
    parking_km2: float,
    pv_color: str,
    parking_color: str,
    fig_size_in: tuple[float, float],
    x_headroom: float,
    text_color: str,
    sub_text_color: str,
    grid_color: str,
    axis_color: str,
) -> plt.Figure:
    """現在の PV 面積と、全車室に載せたときの PV 面積（PV + 駐車場）を横棒で並べる。"""
    total = pv_km2 + parking_km2
    fig, ax = plt.subplots(figsize=fig_size_in)
    rows = [1, 0]   # 上: 現在の PV、下: 全車室に設置した場合
    height = 0.58
    # 白い縁で、積み上げた 2 つの棒のあいだにすき間を見せる
    ax.barh(rows, [pv_km2, pv_km2], height=height, color=pv_color, edgecolor="white", linewidth=1.2, zorder=3)
    ax.barh(rows[1], parking_km2, left=pv_km2, height=height, color=parking_color, edgecolor="white", linewidth=1.2, zorder=3)

    for row in rows:
        ax.text(pv_km2 * 0.02, row, f"PV  {pv_km2:.2f}", ha="left", va="center", color=text_color, zorder=4)
    ax.text(pv_km2 + parking_km2 * 0.03, rows[1], f"＋ 駐車場（車室）  {parking_km2:.2f}", ha="left", va="center", color="white", zorder=4)
    ax.text(total, rows[1], f"  = {total:.2f} km²（現在の {total / pv_km2:.2f} 倍）", ha="left", va="center", color=text_color)

    ax.set_yticks(rows)
    ax.set_yticklabels(["現在の PV", "全車室に設置した場合"], color=text_color)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, math.ceil(total * x_headroom / 10) * 10)
    ax.set_xlabel("面積（km²）", color=sub_text_color)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", colors=sub_text_color)
    ax.xaxis.grid(True, color=grid_color, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(axis_color)
    ax.spines["bottom"].set_linewidth(0.6)
    fig.tight_layout()
    return fig


def plot_class_map(
    gdf: gpd.GeoDataFrame,
    classes: np.ndarray,
    colors: list[str],
    edge_color: str,
    edge_width: float,
    outline: gpd.GeoSeries,
    outline_color: str,
    name_points: dict[str, shapely.Point],
    fig_size_in: tuple[float, float],
    right_margin: float,
    text_color: str,
    name_font_size: float,
) -> tuple[plt.Figure, plt.Axes]:
    """区分（0, 1, 2, …）ごとに色を塗った地図。凡例は add_patch_legend か add_colorbar_legend で付ける。"""
    fig, ax = plt.subplots(figsize=fig_size_in)
    gdf.plot(ax=ax, color=[colors[c] for c in classes], edgecolor=edge_color, linewidth=edge_width)
    outline.boundary.plot(ax=ax, color=outline_color, linewidth=0.5)
    for name, point in name_points.items():
        ax.annotate(
            name, (point.x, point.y), ha="center", va="center", fontsize=name_font_size, color=text_color,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )
    min_x, _, max_x, _ = outline.total_bounds
    ax.set_xlim(min_x, max_x + (max_x - min_x) * right_margin)
    ax.set_axis_off()
    ax.set_aspect("equal")
    # 地図を図いっぱいに描く（カラーバーを付けるときは、その分がこの範囲から取られる）
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
    return fig, ax


def add_patch_legend(ax: plt.Axes, colors: list[str], labels: list[str], title: str, font_size: float) -> None:
    """右下（海の上）に、濃い区分を上にして色見本の凡例を置く。"""
    handles = [Patch(color=color, label=label) for color, label in zip(colors, labels)][::-1]
    ax.legend(
        handles=handles, loc="lower right", frameon=False, fontsize=font_size, title=title,
        title_fontsize=font_size, handlelength=1, handleheight=0.9, borderaxespad=0, alignment="left",
    )


def add_colorbar_legend(
    fig: plt.Figure,
    ax: plt.Axes,
    colors: list[str],
    bounds: list[float],
    tick_labels: list[str],
    label: str,
    font_size: float,
    sub_text_color: str,
) -> None:
    """地図の下に、区分ごとの色を同じ幅で並べた横長のカラーバーを置く。目盛りは区分の境目。"""
    norm = BoundaryNorm(bounds, len(colors))
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=ListedColormap(colors))
    colorbar = fig.colorbar(mappable, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, ticks=bounds)
    colorbar.ax.set_xticklabels(tick_labels)
    colorbar.ax.tick_params(labelsize=font_size, colors=sub_text_color, length=2, width=0.5)
    colorbar.set_label(label, fontsize=font_size, color=sub_text_color)
    colorbar.outline.set_visible(False)


def vertical_label(name: str) -> str:
    """市町村名を 1 文字ずつ改行して縦書きにする（長音符「ー」は回さないので、含む名前では見た目に注意）。"""
    return "\n".join(name)


def plot_area_bars(
    areas: pd.Series,
    color: str,
    ylabel: str,
    y_max: float,
    fig_size_in: tuple[float, float],
    bar_width: float,
    name_font_size: float,
    name_color: str,
    text_color: str,
    sub_text_color: str,
    grid_color: str,
    axis_color: str,
) -> plt.Figure:
    """市町村別の面積を、渡された順（大きい順）に縦棒で描く。"""
    n = len(areas)
    fig, ax = plt.subplots(figsize=fig_size_in)
    ax.bar(range(n), areas.values, width=bar_width, color=color, zorder=3)

    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(0, y_max)
    ax.set_xticks(range(n))
    ax.set_xticklabels(
        [vertical_label(name) for name in areas.index],
        fontsize=name_font_size, color=name_color, linespacing=0.92, va="top",
    )
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", length=0, colors=sub_text_color)
    ax.yaxis.grid(True, color=grid_color, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(axis_color)
    ax.spines["bottom"].set_linewidth(0.6)

    # 縦軸の名前は回さず、左上に横書きで置く
    ax.text(0, 1.04, ylabel, transform=ax.transAxes, ha="left", va="bottom", color=text_color)

    # 数字は最大の棒にだけ付ける（全部に付けると読めない）。縦軸の目盛りと並ばないよう棒の右に置く
    ax.annotate(
        f"{areas.iloc[0]:.2f}", (bar_width / 2, areas.iloc[0]), xytext=(2, 0), textcoords="offset points",
        ha="left", va="top", color=text_color,
    )

    fig.tight_layout()
    return fig


def plot_scatter(
    pv_km2: pd.Series,
    parking_km2: pd.Series,
    above_color: str,
    below_color: str,
    log_scale: bool,
    label_positions: dict[str, tuple[float, float]],
    leader_min_km2: float,
    fig_size_in: tuple[float, float],
    text_color: str,
    sub_text_color: str,
    grid_color: str,
    axis_color: str,
) -> plt.Figure:
    """市町村ごとの PV 面積（横）と駐車場面積（縦）。1:1 の線より上（駐車場の方が多い）を above_color で塗る。"""
    fig, ax = plt.subplots(figsize=fig_size_in)
    upper = max(pv_km2.max(), parking_km2.max())
    if log_scale:
        lim = (10 ** math.floor(math.log10(min(pv_km2.min(), parking_km2.min()))), 10 ** math.ceil(math.log10(upper)))
        ax.set_xscale("log")
        ax.set_yscale("log")
    else:
        lim = (0, math.ceil(upper))
    ax.plot(lim, lim, color="#999999", linewidth=0.8, zorder=1)
    ax.text(lim[1], lim[1], "1:1 ", ha="right", va="bottom", color=sub_text_color)

    above = parking_km2 > pv_km2
    ax.scatter(pv_km2[above], parking_km2[above], s=18, color=above_color, edgecolor="white", linewidth=0.6, zorder=3,
               label=f"駐車場 ＞ PV（{above.sum()}）")
    ax.scatter(pv_km2[~above], parking_km2[~above], s=18, color=below_color, edgecolor="white", linewidth=0.6, zorder=3,
               label=f"駐車場 ＜ PV（{(~above).sum()}）")
    for name, (label_x, label_y) in label_positions.items():
        point = (pv_km2[name], parking_km2[name])
        if log_scale:
            ax.annotate(name, point, xytext=(4, -4), textcoords="offset points", fontsize=6.5, color=text_color)
            continue
        far = math.hypot(label_x - point[0], label_y - point[1]) >= leader_min_km2
        ax.annotate(
            name, point, xytext=(label_x, label_y), textcoords="data", ha="left", va="center",
            fontsize=6.5, color=text_color,
            arrowprops=dict(arrowstyle="-", color="#9a9a9a", linewidth=0.5, shrinkA=1, shrinkB=2) if far else None,
        )

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("PV 面積（km²）", color=text_color)
    ax.set_ylabel("駐車場（車室）面積（km²）", color=text_color)
    ax.tick_params(axis="both", length=0, colors=sub_text_color)
    ax.grid(True, color=grid_color, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(axis_color)
        ax.spines[side].set_linewidth(0.6)
    ax.legend(loc="lower right", frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0.4)
    fig.tight_layout()
    return fig


def man_label(value: float, _pos) -> str:
    """目盛りの数を「20万」のように万単位で書く（0 は「0」）。"""
    return f"{value / 10_000:.0f}万" if value > 0 else "0"


def plot_regression_scatter(
    x: pd.Series,
    y: pd.Series,
    x_tick_step: float,
    outlier_sigma: float,
    point_color: str,
    line_color: str,
    name_color: str,
    fig_size_in: tuple[float, float],
    tick_font_size: float,
    note_font_size: float,
) -> plt.Figure:
    """市町村ごとの x（人口・乗用車数）と y（駐車場面積）の散布図に、最小二乗の回帰直線を引く。

    左上に n・相関係数 r・回帰の RMSE を書き、残差の大きい市町村（|残差| > outlier_sigma × 残差の標準偏差）に名前を書く。
    """
    xs, ys, names = x.to_numpy(dtype=float), y.to_numpy(dtype=float), y.index
    slope, intercept = np.polyfit(xs, ys, 1)
    r = np.corrcoef(xs, ys)[0, 1]
    residuals = ys - (slope * xs + intercept)
    rmse = np.sqrt(np.mean(residuals ** 2))
    outliers = np.abs(residuals) > outlier_sigma * np.std(residuals)

    fig, ax = plt.subplots(figsize=fig_size_in)
    ax.scatter(xs, ys, s=20, color=point_color, zorder=3)
    line_x = np.linspace(0, xs.max() * 1.05, 300)
    ax.plot(line_x, slope * line_x + intercept, color=line_color, linewidth=1.5, zorder=2)

    # 名前は点の右上に書く。右寄りの点は左へ、上寄りの点は下へずらして、図からはみ出さないようにする
    for i in np.flatnonzero(outliers):
        right, top = xs[i] > xs.max() * 0.55, ys[i] > ys.max() * 0.55
        ax.annotate(
            names[i], (xs[i], ys[i]), xytext=(-5 if right else 5, -12 if top else 5), textcoords="offset points",
            ha="right" if right else "left", fontsize=note_font_size, color=name_color,
        )

    ax.text(
        0.05, 0.95, f"$n$ = {len(xs)}\n$r$ = {r:.3f}\nRMSE = {rmse:.3f}", transform=ax.transAxes,
        ha="left", va="top", fontsize=note_font_size,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="lightgray"),
    )

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(x_tick_step))
    ax.xaxis.set_major_formatter(FuncFormatter(man_label))
    ax.tick_params(axis="both", labelsize=tick_font_size)
    ax.set_box_aspect(1)
    fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, output_dir: Path, name: str, formats: list[str], dpi: int) -> None:
    for fmt in formats:
        path = output_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
        print(f"Saved: {path}")
    plt.close(fig)


# ---------- 全体の流れ ----------

def main() -> None:
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": FONT_SIZE,
        "pdf.fonttype": 42,   # FORMATS に pdf を足すとき用。標準の Type 3 では日本語を含む pdf を書き出せない
    })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    munis = read_municipalities(PARKING_GPKG, PV_GPKG, layer=MUNICIPALITIES_LAYER, m2_per_km2=M2_PER_KM2, crs=METRIC_CRS)
    outline = gpd.GeoSeries([munis.union_all()], crs=METRIC_CRS)
    parking_total, pv_total = munis["parking_km2"].sum(), munis["pv_km2"].sum()
    print(f"{len(munis)} 市町村、駐車場 {parking_total:.3f} km2、PV {pv_total:.3f} km2")

    # 全車室に載せたときの PV 面積
    fig = plot_summary_bar(
        pv_total, parking_total, pv_color=PV_COLOR, parking_color=PARKING_COLOR, fig_size_in=SUMMARY_FIG_SIZE_IN,
        x_headroom=SUMMARY_X_HEADROOM, text_color=TEXT_COLOR, sub_text_color=SUB_TEXT_COLOR,
        grid_color=GRID_COLOR, axis_color=AXIS_COLOR,
    )
    save_figure(fig, OUTPUT_DIR, "pv_area_with_carports", formats=FORMATS, dpi=DPI)

    # 市町村の地図（面積 / 行政面積、駐車場 / PV）。凡例は下のカラーバー
    n_share = len(SHARE_BOUNDS_PCT) - 1
    for name, column, ramp, label in [
        ("map_parking_share", "parking_km2", PARKING_RAMP, "駐車場面積 / 行政面積（%）"),
        ("map_pv_share", "pv_km2", PV_RAMP, "PV 面積 / 行政面積（%）"),
    ]:
        share_pct = munis[column] / munis["area_km2"] * 100
        if share_pct.max() > SHARE_BOUNDS_PCT[-1]:
            print(f"warning: {name}: {SHARE_BOUNDS_PCT[-1]}% を超える市町村があります（最も濃い色で塗ります）")
        colors = ramp_colors(ramp, n=n_share, start=0.1)
        fig, ax = plot_class_map(
            munis, np.digitize(share_pct, SHARE_BOUNDS_PCT[1:-1]), colors=colors, edge_color="white", edge_width=0.35,
            outline=outline, outline_color=OUTLINE_COLOR, name_points={}, fig_size_in=MUNI_MAP_FIG_SIZE_IN,
            right_margin=0, text_color=TEXT_COLOR, name_font_size=LEGEND_FONT_SIZE,
        )
        add_colorbar_legend(
            fig, ax, colors=colors, bounds=SHARE_BOUNDS_PCT, tick_labels=[f"{b:g}" for b in SHARE_BOUNDS_PCT],
            label=label, font_size=LEGEND_FONT_SIZE, sub_text_color=SUB_TEXT_COLOR,
        )
        save_figure(fig, OUTPUT_DIR, name, formats=FORMATS, dpi=DPI)

    ratio = munis["parking_km2"] / munis["pv_km2"]
    if ratio.min() < RATIO_BOUNDS[0] or ratio.max() > RATIO_BOUNDS[-1]:
        print(f"warning: 駐車場 / PV が {RATIO_TICK_LABELS[0]}〜{RATIO_TICK_LABELS[-1]} の外の市町村があります（両端の色で塗ります）")
    fig, ax = plot_class_map(
        munis, np.digitize(ratio, RATIO_BOUNDS[1:-1]), colors=RATIO_COLORS, edge_color="white", edge_width=0.35,
        outline=outline, outline_color=OUTLINE_COLOR,
        name_points={name: munis.geometry[name].representative_point() for name in RATIO_MAP_LABELS},
        fig_size_in=MUNI_MAP_FIG_SIZE_IN, right_margin=0, text_color=TEXT_COLOR, name_font_size=LEGEND_FONT_SIZE,
    )
    add_colorbar_legend(
        fig, ax, colors=RATIO_COLORS, bounds=RATIO_BOUNDS, tick_labels=RATIO_TICK_LABELS,
        label="駐車場面積 / PV 面積\n← PV の方が多い　　駐車場の方が多い →", font_size=LEGEND_FONT_SIZE,
        sub_text_color=SUB_TEXT_COLOR,
    )
    save_figure(fig, OUTPUT_DIR, "map_parking_pv_ratio", formats=FORMATS, dpi=DPI)

    # 市町村別の縦棒（縦軸は 2 つの図で同じ範囲にする）
    y_max = math.ceil(max(munis["parking_km2"].max(), munis["pv_km2"].max()))
    for name, column, color, ylabel in [
        ("municipality_parking_area", "parking_km2", PARKING_BAR_COLOR, "駐車場（車室）面積（km²）"),
        ("municipality_pv_area", "pv_km2", PV_BAR_COLOR, "PV 面積（km²）"),
    ]:
        fig = plot_area_bars(
            munis[column].sort_values(ascending=False), color=color, ylabel=ylabel, y_max=y_max,
            fig_size_in=BAR_FIG_SIZE_IN, bar_width=BAR_WIDTH, name_font_size=NAME_FONT_SIZE, name_color=NAME_COLOR,
            text_color=TEXT_COLOR, sub_text_color=SUB_TEXT_COLOR,
            grid_color=GRID_COLOR, axis_color=AXIS_COLOR,
        )
        save_figure(fig, OUTPUT_DIR, name, formats=FORMATS, dpi=DPI)

    # 散布図
    fig = plot_scatter(
        munis["pv_km2"], munis["parking_km2"], above_color=PARKING_COLOR, below_color=PV_COLOR,
        log_scale=SCATTER_LOG_SCALE, label_positions=SCATTER_LABEL_POSITIONS, leader_min_km2=SCATTER_LEADER_MIN_KM2,
        fig_size_in=SCATTER_FIG_SIZE_IN, text_color=TEXT_COLOR, sub_text_color=SUB_TEXT_COLOR,
        grid_color=GRID_COLOR, axis_color=AXIS_COLOR,
    )
    save_figure(fig, OUTPUT_DIR, "scatter_parking_vs_pv", formats=FORMATS, dpi=DPI)

    # 人口・乗用車数と駐車場面積の散布図（回帰直線つき）
    other = read_other_data(OTHER_DATA_CSV, munis.index)
    for name, column, tick_step in [
        ("scatter_population_vs_parking", "population", POPULATION_TICK_STEP),
        ("scatter_car_vs_parking", "car", CAR_TICK_STEP),
    ]:
        fig = plot_regression_scatter(
            other[column], munis["parking_km2"], x_tick_step=tick_step, outlier_sigma=REGRESSION_OUTLIER_SIGMA,
            point_color=REGRESSION_POINT_COLOR, line_color=REGRESSION_LINE_COLOR, name_color=REGRESSION_NAME_COLOR,
            fig_size_in=REGRESSION_FIG_SIZE_IN, tick_font_size=REGRESSION_TICK_FONT_SIZE,
            note_font_size=REGRESSION_NOTE_FONT_SIZE,
        )
        save_figure(fig, OUTPUT_DIR, name, formats=FORMATS, dpi=DPI)

    # 1 km メッシュの地図
    cells = make_mesh_cells(outline.to_crs(GEOGRAPHIC_CRS).iloc[0], lat_div=MESH_LAT_DIV, lon_div=MESH_LON_DIV, crs=GEOGRAPHIC_CRS)
    cells_metric = cells.to_crs(METRIC_CRS)
    mesh_labels = ["0 m²"] + range_labels(MESH_THRESHOLDS_M2, fmt=lambda t: f"{t:,}", unit=" m²")
    n_mesh = len(MESH_THRESHOLDS_M2) + 1
    for name, gpkg_path, ramp, title in [
        ("mesh_parking_area", PARKING_GPKG, PARKING_RAMP, "メッシュ内の駐車場面積"),
        ("mesh_pv_area", PV_GPKG, PV_RAMP, "メッシュ内の PV 面積"),
    ]:
        centroids = read_centroids(gpkg_path, layer=ALL_LAYER, metric_crs=METRIC_CRS, geographic_crs=GEOGRAPHIC_CRS)
        sums = sum_by_mesh(cells, centroids, lat_div=MESH_LAT_DIV, lon_div=MESH_LON_DIV)
        classes = np.where(sums == 0, 0, np.digitize(sums, MESH_THRESHOLDS_M2) + 1)
        colors = [MESH_ZERO_COLOR] + ramp_colors(ramp, n=n_mesh, start=0.12)
        fig, ax = plot_class_map(
            cells_metric, classes, colors=colors, edge_color="none", edge_width=0,
            outline=outline, outline_color=OUTLINE_COLOR, name_points={}, fig_size_in=MESH_MAP_FIG_SIZE_IN,
            right_margin=MESH_MAP_RIGHT_MARGIN, text_color=TEXT_COLOR, name_font_size=LEGEND_FONT_SIZE,
        )
        add_patch_legend(ax, colors=colors, labels=mesh_labels, title=title, font_size=LEGEND_FONT_SIZE)
        save_figure(fig, OUTPUT_DIR, name, formats=FORMATS, dpi=DPI)
        print(f"  {gpkg_path.name}: {len(centroids)} ポリゴン、{len(cells)} メッシュ中 {(sums > 0).sum()} メッシュに面積あり")


if __name__ == "__main__":
    main()
