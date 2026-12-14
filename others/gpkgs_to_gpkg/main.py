# 地域ごとの gpkg（post-processing の出力）を 1 つの gpkg にまとめる。
# 各地域のタイルは境界と intersects するものを取っているので、隣の地域と同じ駐車場が重複している。
# そこで各地域のポリゴンを自分の行政界で切り取ってから結合し、area_m2 を測地線面積で付け直す。
# 出力には次のレイヤーを入れる:
#   ALL_LAYER            : 全ポリゴン
#   MUNICIPALITIES_LAYER : 地域ごとに 1 行（行政界、行政面積、駐車場の面積・比率）
#   地域名               : 地域別のポリゴン

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pyproj
import shapely

base = Path(__file__).parent
INPUT_DIR = base / "input"
BOUNDARY_DIR = base / "input_boundary"   # 境界データ（*.geojson をサブフォルダも含めて全部読む）
OUTPUT_PATH = base / "output" / "merged.gpkg"

# 境界データの列名と、地域として扱わない名前（国土数値情報 N03 の場合。GADM なら NAME_1 / NAME_2 など）
PREFECTURE_COL = "N03_001"
MUNICIPALITY_COL = "N03_004"
EXCLUDE_NAMES = ["所属未定地"]

ALL_LAYER = "all"
MUNICIPALITIES_LAYER = "municipalities"
OUTPUT_CRS = "EPSG:4326"
ELLIPSOID = "GRS80"   # JGD2011 の楕円体。WGS84 との面積の差は実質ゼロなので、海外でも変えなくてよい


def load_boundaries(
    boundary_dir: Path,
    crs: str,
    prefecture_col: str,
    municipality_col: str,
    exclude_names: list[str],
) -> gpd.GeoDataFrame:
    """境界を読み、(都道府県, 地域) ごとに dissolve する（政令市の区はまとめる）。"""
    paths = sorted(boundary_dir.glob("**/*.geojson"))
    if not paths:
        raise FileNotFoundError(f"No .geojson boundary files found in {boundary_dir}")

    gdfs = []
    source_of: dict[str, Path] = {}
    for path in paths:
        gdf = gpd.read_file(path).to_crs(crs)
        # 年の違う境界データが混ざると、dissolve で黙って重ね合わされてしまうので止める
        for prefecture in gdf[prefecture_col].dropna().unique():
            if prefecture in source_of:
                raise ValueError(f"{prefecture} の境界が 2 つのファイルにあります: {source_of[prefecture]}, {path}")
            source_of[prefecture] = path
        gdfs.append(gdf)

    gdf = pd.concat(gdfs, ignore_index=True)
    gdf = gdf[gdf[municipality_col].notna() & ~gdf[municipality_col].isin(exclude_names)]
    gdf = gdf.rename(columns={prefecture_col: "prefecture", municipality_col: "municipality"})
    return gdf.dissolve(by=["prefecture", "municipality"], as_index=False)[["prefecture", "municipality", "geometry"]]


def read_all_layers(gpkg_path: Path, crs: str) -> gpd.GeoDataFrame:
    """gpkg の全レイヤーを読み、crs に揃えて 1 つにまとめる。

    QGIS が保存するスタイルの表（layer_styles）のような、ジオメトリのないレイヤーは読まない。
    """
    layers = gpd.list_layers(gpkg_path)
    names = layers.loc[layers["geometry_type"].notna(), "name"]
    gdfs = [gpd.read_file(gpkg_path, layer=layer).to_crs(crs) for layer in names]
    gdfs = [g for g in gdfs if not g.empty]
    if not gdfs:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    return pd.concat(gdfs, ignore_index=True)


def clip_to_boundary(gdf: gpd.GeoDataFrame, boundary: shapely.Geometry) -> gpd.GeoDataFrame:
    """行政界で切り取り、MultiPolygon は分解して、境界に接しただけの線・点を除く。"""
    clipped = gpd.clip(gdf[["geometry"]], boundary).explode(index_parts=False)
    return clipped[clipped.geom_type == "Polygon"].reset_index(drop=True)


def geodesic_area_m2(geometries: gpd.GeoSeries, ellipsoid: str) -> np.ndarray:
    """経緯度のポリゴンの楕円体上の面積（m2）。外周を反時計回り・穴を時計回りに揃えてから計算する。"""
    geod = pyproj.Geod(ellps=ellipsoid)
    oriented = shapely.orient_polygons(geometries.values)
    return np.array([abs(geod.geometry_area_perimeter(g)[0]) for g in oriented])


def summarize_municipalities(boundaries: gpd.GeoDataFrame, parking: gpd.GeoDataFrame, ellipsoid: str) -> gpd.GeoDataFrame:
    """地域ごとに、行政面積と駐車場の面積・比率をまとめる。

    area_m2 は境界ポリゴンから計算した値で、国土地理院の面積調の公表値とは一致しない場合がある。
    駐車場のデータがない地域（gpkg がない・0 件）は、parking の列を NULL にして 0 と区別する。
    ポリゴン数は駐車場の数ではない（1 つの駐車場が分かれたり、隣どうしがつながったりする）ので集計しない。
    """
    summary = (
        parking.groupby(["prefecture", "municipality"])["area_m2"]
        .sum()
        .rename("parking_area_m2")
        .reset_index()
    )
    gdf = boundaries.merge(summary, on=["prefecture", "municipality"], how="left")
    gdf["area_m2"] = geodesic_area_m2(gdf.geometry, ellipsoid=ellipsoid)
    gdf["parking_ratio"] = gdf["parking_area_m2"] / gdf["area_m2"]
    columns = ["prefecture", "municipality", "area_m2", "parking_area_m2", "parking_ratio", "geometry"]
    return gdf[columns]


def main() -> None:
    gpkg_files = sorted(INPUT_DIR.glob("*.gpkg"))
    if not gpkg_files:
        raise FileNotFoundError(f"No .gpkg files found in {INPUT_DIR}")
    input_cities = {p.stem for p in gpkg_files}

    boundaries = load_boundaries(
        BOUNDARY_DIR,
        crs=OUTPUT_CRS,
        prefecture_col=PREFECTURE_COL,
        municipality_col=MUNICIPALITY_COL,
        exclude_names=EXCLUDE_NAMES,
    )

    gdfs = []
    empty_cities = []
    for gpkg_path in gpkg_files:
        city = gpkg_path.stem
        matched = boundaries[boundaries["municipality"] == city]
        if len(matched) != 1:
            raise ValueError(f"{city}: 境界データに {len(matched)} 件一致しました（1 件のはず）")
        prefecture = matched["prefecture"].iloc[0]

        gdf = read_all_layers(gpkg_path, crs=OUTPUT_CRS)
        if gdf.empty:
            print(f"warning: {city}: ポリゴンが 0 件なので skip")
            empty_cities.append(city)
            continue

        clipped = clip_to_boundary(gdf, matched.geometry.iloc[0])
        clipped["prefecture"] = prefecture
        clipped["municipality"] = city
        print(f"{city}: {len(gdf)} → {len(clipped)} polygons")
        gdfs.append(clipped)

    if not gdfs:
        raise ValueError("No features found in any .gpkg file")

    merged = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=OUTPUT_CRS)
    merged["area_m2"] = geodesic_area_m2(merged.geometry, ellipsoid=ELLIPSOID)
    merged = merged[["prefecture", "municipality", "area_m2", "geometry"]]

    # 入力にある都道府県の地域すべて（gpkg がない地域も含める）
    input_prefectures = set(boundaries.loc[boundaries["municipality"].isin(input_cities), "prefecture"])
    municipalities = summarize_municipalities(
        boundaries[boundaries["prefecture"].isin(input_prefectures)].reset_index(drop=True),
        merged,
        ellipsoid=ELLIPSOID,
    )
    missing_cities = sorted(set(municipalities["municipality"]) - input_cities)

    # 書き込み中に merged.gpkg-journal ができないよう、SQLite のジャーナルをメモリに置く。
    # 途中で止まると gpkg が壊れることがあるが、毎回作り直すので再実行すればよい
    pyogrio.set_gdal_config_options({"OGR_SQLITE_JOURNAL": "MEMORY"})

    # 前回の出力に古いレイヤーが残らないよう、毎回作り直す
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.unlink(missing_ok=True)
    merged.to_file(OUTPUT_PATH, driver="GPKG", layer=ALL_LAYER)
    municipalities.to_file(OUTPUT_PATH, driver="GPKG", layer=MUNICIPALITIES_LAYER, mode="a")
    for city, city_gdf in merged.groupby("municipality", sort=True):
        city_gdf.reset_index(drop=True).to_file(OUTPUT_PATH, driver="GPKG", layer=city, mode="a")

    print(f"Saved: {OUTPUT_PATH}")
    print(f"  {len(merged)} polygons, {merged['municipality'].nunique()} municipalities, {merged['area_m2'].sum():,.1f} m2")
    print(
        f"  layers: '{ALL_LAYER}'（全体）, '{MUNICIPALITIES_LAYER}'（地域ごとの集計 {len(municipalities)} 行）"
        f", 地域別 {merged['municipality'].nunique()} レイヤー"
    )
    if empty_cities:
        print(f"  warning: 0 件の地域: {', '.join(empty_cities)}")
    if missing_cities:
        print(f"  warning: gpkg がない地域: {', '.join(missing_cities)}")


if __name__ == "__main__":
    main()
