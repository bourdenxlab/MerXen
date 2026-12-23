"""Atlas regions drawn in section space, and region labels for points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.validation import make_valid
from skimage import measure

from merxen.ccf_registration.atlas import OUTSIDE, REGION_LEVELS, CcfAtlas
from merxen.ccf_registration.fit import SectionFit, section_to_ccf
from merxen.ccf_registration.tissue import TissueMask

COLUMN_PREFIX = "ccf_"
# Region of a cell in a fold, damage or foreign tissue: not known.
EXCLUDED = "excluded"
EXCLUDED_PARCEL = -1


@dataclass(frozen=True)
class SectionMap:
    """Parcellation index of every pixel of a section.

    Attributes:
        parcels: ``(ny, nx)`` parcellation index, 0 outside the brain.
        lower_um: ``(x, y)`` of the outer corner of pixel ``(0, 0)``.
        pixel_um: Pixel edge.
    """

    parcels: np.ndarray
    lower_um: tuple[float, float]
    pixel_um: float

    def pixel_index(
        self, xy_um: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return clipped ``(row, column)`` indices of section points.

        The third array tells which points lie on the map; the indices of the
        others are those of the nearest edge pixel.
        """
        index = np.floor((xy_um - np.array(self.lower_um)) / self.pixel_um)
        ny, nx = self.parcels.shape
        inside = ((index >= 0) & (index < (nx, ny))).all(1)
        rows = np.clip(index[:, 1], 0, ny - 1).astype(np.int64)
        return rows, np.clip(index[:, 0], 0, nx - 1).astype(np.int64), inside


def build_section_map(
    fit: SectionFit, atlas: CcfAtlas, mask: TissueMask, *, pixel_um: float = 10.0
) -> SectionMap:
    """Look up the atlas region of every pixel of the section area.

    Args:
        fit: Section fit.
        atlas: Atlas volumes.
        mask: Tissue outline, which sets the extent.
        pixel_um: Pixel edge.

    Returns:
        The map.
    """
    extent = np.array(mask.tissue.shape) * mask.pixel_um
    ny, nx = np.ceil(extent / pixel_um).astype(int)
    parcels = np.zeros((ny, nx), dtype=np.int32)
    xs = mask.lower_um[0] + (np.arange(nx) + 0.5) * pixel_um
    for start in range(0, ny, 256):
        rows = np.arange(start, min(start + 256, ny))
        ys = mask.lower_um[1] + (rows + 0.5) * pixel_um
        grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        parcels[rows] = atlas.parcel_at(section_to_ccf(fit, grid)).reshape(-1, nx)
    return SectionMap(parcels, mask.lower_um, pixel_um)


def annotate_points(
    fit: SectionFit,
    atlas: CcfAtlas,
    section: SectionMap,
    xy_um: np.ndarray,
    *,
    excluded: np.ndarray | None = None,
    snap_um: float = 150.0,
) -> pd.DataFrame:
    """Give each point its CCF position and region.

    Points just outside the atlas brain, such as pial cells, take the nearest
    region within ``snap_um`` and are marked in ``ccf_region_snapped``. Points
    off the map are never snapped and have no border distance: only the
    distance from the map's edge would be known. A point without a position
    is outside the brain and has no coordinate.

    Args:
        fit: Section fit.
        atlas: Atlas volumes.
        section: Region map of the section.
        xy_um: ``(n, 2)`` section microns; NaN where unknown.
        excluded: ``(n,)`` points that keep their CCF position but get the
            region ``EXCLUDED``.
        snap_um: Largest distance to the nearest region.

    Returns:
        One row per point: CCF position (mm), parcellation index, one column
        per region level, the snapped flag, and the distance to the nearest
        border between structures (um), which tells how sensitive the label is
        to registration error.
    """
    known = np.isfinite(xy_um).all(1)
    xy_um = np.where(known[:, None], xy_um, 0.0)
    points = np.where(known[:, None], section_to_ccf(fit, xy_um), np.nan)
    parcels = np.zeros(len(points), dtype=np.int32)
    parcels[known] = atlas.parcel_at(points[known])
    rows, columns, inside = section.pixel_index(xy_um)
    inside &= known
    outside = inside & (parcels == 0)
    distance, nearest = ndimage.distance_transform_edt(
        section.parcels == 0, return_indices=True
    )
    near = outside & (distance[rows, columns] * section.pixel_um <= snap_um)
    target = nearest[:, rows[near], columns[near]]
    parcels[near] = section.parcels[target[0], target[1]]
    if excluded is None:
        excluded = np.zeros(len(points), dtype=bool)
    parcels[excluded] = EXCLUDED_PARCEL
    frame = pd.DataFrame(points.astype(np.float32), columns=_position_columns())
    frame[f"{COLUMN_PREFIX}parcellation_index"] = parcels
    regions = atlas.region_table(parcels)
    regions.loc[excluded] = EXCLUDED
    for level in REGION_LEVELS:
        frame[COLUMN_PREFIX + level] = pd.Categorical(regions[level])
    frame[f"{COLUMN_PREFIX}region_snapped"] = near & (parcels > 0)
    codes = _level_codes(section, atlas, "structure")
    inner = ndimage.distance_transform_edt(~_borders(codes)) * section.pixel_um
    frame[f"{COLUMN_PREFIX}border_distance_um"] = np.where(
        inside & ~excluded, inner[rows, columns], np.nan
    ).astype(np.float32)
    return frame


def _position_columns() -> list[str]:
    return [f"{COLUMN_PREFIX}{axis}_mm" for axis in ("ap", "dv", "ml")]


def _level_codes(section: SectionMap, atlas: CcfAtlas, level: str) -> np.ndarray:
    """Return integer codes of one region level per pixel, 0 = outside."""
    labels = atlas.terms[level]
    names = [name for name in labels.unique() if name != OUTSIDE]
    code = {name: index + 1 for index, name in enumerate(names)}
    table = np.zeros(int(labels.index.max()) + 1, dtype=np.int32)
    table[labels.index] = [code.get(name, 0) for name in labels]
    codes: np.ndarray = table[section.parcels]
    return codes


def _borders(codes: np.ndarray) -> np.ndarray:
    """Return pixels whose right or lower neighbour has another code."""
    out = np.zeros(codes.shape, dtype=bool)
    out[:, :-1] |= codes[:, :-1] != codes[:, 1:]
    out[:-1] |= codes[:-1] != codes[1:]
    return out


def region_features(
    section: SectionMap,
    atlas: CcfAtlas,
    level: str,
    mask: TissueMask,
    *,
    margin_um: float = 150.0,
    min_area_um2: float = 2000.0,
    simplify_um: float = 5.0,
) -> dict[str, Any]:
    """Return the regions of one level as a GeoJSON feature collection.

    Args:
        section: Region map.
        atlas: Atlas terms and colours.
        level: One of ``REGION_LEVELS``.
        mask: Regions are drawn on the tissue and ``margin_um`` around it.
        margin_um: See ``mask``.
        min_area_um2: Smaller parts are dropped.
        simplify_um: Tolerance of the line simplification.

    Returns:
        One feature per region, ``(x, y)`` coordinates in section microns.
    """
    codes = _level_codes(section, atlas, level)
    ny, nx = codes.shape
    distance = ndimage.distance_transform_edt(~mask.tissue) * mask.pixel_um
    scale = section.pixel_um / mask.pixel_um
    rows = np.minimum(((np.arange(ny) + 0.5) * scale).astype(int), len(distance) - 1)
    columns = np.minimum(
        ((np.arange(nx) + 0.5) * scale).astype(int), distance.shape[1] - 1
    )
    codes = np.where(distance[np.ix_(rows, columns)] <= margin_um, codes, 0)
    labels = atlas.terms[level]
    names = [name for name in labels.unique() if name != OUTSIDE]
    features = []
    boxes = ndimage.find_objects(codes, max_label=len(names))
    for index, box in enumerate(boxes):
        if box is None:
            continue
        shape = polygonise(codes[box] == index + 1, min_area_um2, section.pixel_um)
        if shape is None:
            continue
        corner = np.array([box[1].start, box[0].start]) * section.pixel_um
        shape = _shift(shape.simplify(simplify_um), corner + np.array(section.lower_um))
        parcel = labels.index[labels == names[index]][0]
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(shape),
                "properties": {
                    "role": "atlas_region",
                    "level": level,
                    "acronym": names[index],
                    "name": str(atlas.names.at[parcel, level]),
                    "color": str(atlas.colors.at[parcel, level]),
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def polygonise(
    region: np.ndarray, min_area_um2: float, pixel_um: float
) -> Polygon | MultiPolygon | None:
    """Trace a binary mask, with holes, in microns from its own corner."""
    padded = np.pad(region, 1).astype(np.float32)
    rings = [
        Polygon((line[:, ::-1] - 0.5) * pixel_um)
        for line in measure.find_contours(padded, 0.5)
        if len(line) >= 4
    ]
    rings = sorted((r for r in rings if r.is_valid), key=lambda r: -r.area)
    # Contours nest: every ring toggles between region and hole.
    result: Any = Polygon()
    for ring in rings:
        if ring.area >= min_area_um2:
            result = result.symmetric_difference(ring)
    if result.is_empty:
        return None
    valid = make_valid(result)
    parts = [
        part
        for part in getattr(valid, "geoms", [valid])
        if isinstance(part, Polygon) and part.area >= min_area_um2
    ]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def _shift(shape: Any, offset: np.ndarray) -> Any:
    """Translate a geometry."""
    return translate(shape, float(offset[0]), float(offset[1]))
