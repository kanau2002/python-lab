from __future__ import annotations

import geopandas as gpd
from shapely import union_all


def run_merge(gdf: gpd.GeoDataFrame, merge_buffer_m: float = 0.2) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf

    print(f"Merging {len(gdf)} polygons across tiles...")
    if merge_buffer_m > 0:
        grown = gdf.geometry.buffer(merge_buffer_m, join_style="mitre")
        merged = union_all(grown.values).buffer(-merge_buffer_m, join_style="mitre")
    else:
        merged = union_all(gdf.geometry.values)

    gdf_merged = (
        gpd.GeoDataFrame(geometry=[merged], crs=gdf.crs)
        .explode(index_parts=False)
        .reset_index(drop=True)
    )
    gdf_merged = gdf_merged[~gdf_merged.geometry.is_empty].reset_index(drop=True)

    print(f"Merge done: {len(gdf)} → {len(gdf_merged)} polygons")
    return gdf_merged