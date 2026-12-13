# gpkgs_to_gpkg の出力 gpkg から、全体のポリゴンが入ったレイヤー（all）だけを GeoJSON に変換する。
# input/ にある *.gpkg ごとに、同じ名前の output/<名前>.geojson を作る（例: 駐車場.gpkg → 駐車場.geojson）。

from pathlib import Path

import geopandas as gpd

base = Path(__file__).parent
INPUT_DIR = base / "input"
OUTPUT_DIR = base / "output"

LAYER = "all"             # gpkgs_to_gpkg の ALL_LAYER
OUTPUT_CRS = "EPSG:4326"  # GeoJSON の仕様（RFC 7946）は WGS84 の経緯度


def gpkg_to_geojson(gpkg_path: Path, geojson_path: Path, layer: str, crs: str) -> int:
    """gpkg の 1 レイヤーを crs に揃えて GeoJSON に書き出し、件数を返す。"""
    gdf = gpd.read_file(gpkg_path, layer=layer).to_crs(crs)
    # 前回の出力が残っていても上書きされるよう、先に消す
    geojson_path.unlink(missing_ok=True)
    gdf.to_file(geojson_path, driver="GeoJSON")
    return len(gdf)


def main() -> None:
    gpkg_files = sorted(INPUT_DIR.glob("*.gpkg"))
    if not gpkg_files:
        raise FileNotFoundError(f"No .gpkg files found in {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for gpkg_path in gpkg_files:
        geojson_path = OUTPUT_DIR / f"{gpkg_path.stem}.geojson"
        n = gpkg_to_geojson(gpkg_path, geojson_path, layer=LAYER, crs=OUTPUT_CRS)
        print(f"Saved: {geojson_path}  ({n} features)")


if __name__ == "__main__":
    main()
