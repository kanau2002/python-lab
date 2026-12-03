from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.affinity import rotate
from shapely.geometry import MultiPolygon, Polygon


def _snap_ring(coords: np.ndarray, tol_m: float) -> np.ndarray:
    # Snap nearby x (and y) values to their mean so that edges become straight.
    pts = coords.copy()
    for axis in (1, 0):
        vals = pts[:, axis].copy()
        visited = np.zeros(len(vals), dtype=bool)
        for i in range(len(vals)):
            if visited[i]:
                continue
            mask = (np.abs(vals - vals[i]) < tol_m) & ~visited
            pts[mask, axis] = vals[mask].mean()
            visited[mask] = True
    return pts


def _regularize_single(polygon: Polygon, tol_m: float) -> Polygon | MultiPolygon:
    mrr = polygon.minimum_rotated_rectangle
    if not isinstance(mrr, Polygon):
        return polygon

    mrr_coords = np.array(mrr.exterior.coords[:-1])
    edges = np.diff(np.vstack([mrr_coords, mrr_coords[:1]]), axis=0)
    longest = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    theta = np.degrees(np.arctan2(longest[1], longest[0]))

    origin = polygon.centroid
    derot = rotate(polygon, -theta, origin=origin)
    shell = _snap_ring(np.array(derot.exterior.coords[:-1]), tol_m)
    if len(shell) < 3:
        return polygon

    # Keep the holes (buildings, planting strips inside the lot).
    result = Polygon(shell, holes=[ring.coords for ring in derot.interiors])
    if not result.is_valid:
        result = result.buffer(0)
    if result.is_empty:
        return polygon

    result = rotate(result, theta, origin=origin)
    return result if result.is_valid else result.buffer(0)


def _regularize(geom, tol_m: float):
    try:
        if isinstance(geom, MultiPolygon):
            parts = [_regularize_single(p, tol_m) for p in geom.geoms]
            return MultiPolygon([g for p in parts for g in getattr(p, "geoms", [p])])
        if isinstance(geom, Polygon):
            return _regularize_single(geom, tol_m)
    except Exception:
        pass
    return geom


def _log_area(label: str, gdf: gpd.GeoDataFrame) -> None:
    print(f"  {label:<12}: {gdf.area.sum():>14,.1f} m2  ({len(gdf)} polygons)")


def run_export(
    gdf: gpd.GeoDataFrame,
    output_path: Path,
    min_area_sqm: float = 11.5,
    simplify_tol_m: float = 0.25,
    regularize: bool = True,
    regularize_tol_m: float = 0.5,
    output_crs: str = "EPSG:4326",
    output_format: str = "GPKG",
) -> dict[str, float]:
    # gdf must be in a metric CRS (e.g. EPSG:6677).
    total_input = len(gdf)
    gdf = gdf.copy()

    gdf = gdf[gdf.area >= min_area_sqm].reset_index(drop=True)
    after_filter = len(gdf)
    _log_area("min_area", gdf)

    if simplify_tol_m > 0:
        gdf.geometry = gdf.geometry.simplify(simplify_tol_m, preserve_topology=True)
        _log_area("simplify", gdf)

    if regularize:
        gdf.geometry = gdf.geometry.apply(lambda g: _regularize(g, regularize_tol_m))
        _log_area("regularize", gdf)

    gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)
    gdf["area_m2"] = gdf.area
    final_area = float(gdf["area_m2"].sum())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    driver = "GPKG" if output_format == "GPKG" else "GeoJSON"
    write_kwargs: dict = {"driver": driver}
    if driver == "GPKG":
        write_kwargs["layer"] = output_path.stem
    gdf[["geometry", "area_m2"]].to_crs(output_crs).to_file(output_path, **write_kwargs)

    print(f"Export done: input={total_input}, after_filter={after_filter} → {output_path}")
    return {
        "total_input": total_input,
        "after_filter": after_filter,
        "written": len(gdf),
        "final_area_m2": final_area,
    }