"""Pial and white-matter lines of the isocortex, derived from the atlas.

The lines are written in the GeoJSON format of the cortical-depth stage, so
that depth can be computed without manual annotation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon, mapping
from skimage import measure

from merxen.ccf_registration.artifacts import FlaggedArea, flagged_features
from merxen.ccf_registration.atlas import CcfAtlas
from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.fit import SectionFit, section_to_ccf
from merxen.ccf_registration.section_map import (
    SectionMap,
    _level_codes,
    polygonise,
)
from merxen.ccf_registration.tissue import TissueMask

PIAL_DEPTH = 0.1
WHITE_MATTER_DEPTH = 0.9
EXPOSED_UM = 50.0
# A second hemisphere smaller than this share is the first one crossing the
# fitted midline, as happens in hemisections.
MIN_HEMISPHERE_SHARE = 0.15


@dataclass(frozen=True)
class CorticalPiece:
    """Isocortex of one hemisphere.

    Attributes:
        piece_id: Identifier used by the cortical-depth stage.
        ribbon: Cortex polygon in section microns.
        pial: Pial line.
        white_matter: Border of layer 6b with the tissue below, or ``None``
            where the section does not reach it.
        pial_estimated: ``(n, 2)`` pial vertices taken from the atlas because
            the scan cut off the real surface.
        pial_measured: The other pial vertices.
    """

    piece_id: str
    ribbon: Polygon
    pial: LineString
    white_matter: LineString | None
    pial_estimated: np.ndarray = field(repr=False)
    pial_measured: np.ndarray = field(repr=False)


def cortical_pieces(
    fit: SectionFit,
    atlas: CcfAtlas,
    section: SectionMap,
    mask: TissueMask,
    *,
    surface_reach_um: float = 250.0,
    min_area_um2: float = 3e5,
    min_line_um: float = 500.0,
) -> list[CorticalPiece]:
    """Find the cortex of each hemisphere and split its outline.

    The atlas decides what is cortex. Its outer surface is then replaced by the
    observed tissue edge, except where the scan cut the tissue.

    Args:
        fit: Section fit.
        atlas: Atlas volumes.
        section: Region map.
        mask: Tissue outline.
        surface_reach_um: Tissue this far outside the atlas brain still counts
            as cortex when its nearest region is cortex.
        min_area_um2: Smaller pieces are ignored.
        min_line_um: Shorter lines are ignored.

    Returns:
        Up to one piece per hemisphere, larger one first.
    """
    codes = _level_codes(section, atlas, "division")
    names = list(atlas.terms["division"].unique())
    names.remove("outside_brain")
    isocortex = codes == names.index("Isocortex") + 1
    centres = _pixel_centres(section)
    ccf = section_to_ccf(fit, centres.reshape(-1, 2))
    lateral = (ccf[:, 2] - CCF_MIDLINE_ML_MM).reshape(codes.shape)
    depth = atlas.cortical_depth_at(ccf).reshape(codes.shape)
    tissue, scanned = _resample(mask, centres)
    gap, nearest = ndimage.distance_transform_edt(codes == 0, return_indices=True)
    extended = (
        (codes == 0)
        & tissue
        & (gap * section.pixel_um <= surface_reach_um)
        & isocortex[nearest[0], nearest[1]]
    )
    extended &= ~_foreign_tissue(extended, gap * section.pixel_um, surface_reach_um)
    right = lateral >= 0
    observed = (isocortex & tissue) | extended
    share = float((observed & right).sum()) / max(1, int(observed.sum()))
    sides = [right, ~right]
    # Atlas brain that the scan may have cut off.
    missing = (codes > 0) & ~scanned
    if min(share, 1 - share) < MIN_HEMISPHERE_SHARE:
        sides = [np.ones_like(right)]
        # The other hemisphere of a hemisection is absent, not cut off.
        missing &= right if share > 0.5 else ~right
    cortex = observed | (isocortex & missing)
    known = ndimage.distance_transform_edt(
        ~(isocortex & np.isfinite(depth)),
        return_distances=False,
        return_indices=True,
    )
    depth = np.where(extended, 0.0, depth[known[0], known[1]])
    # Distance to where there is neither tissue nor, at a cut, atlas brain.
    empty = ndimage.distance_transform_edt(
        (tissue & ((codes > 0) | extended)) | missing
    )
    pieces = []
    for side in sides:
        labels, count = ndimage.label(_smooth(cortex & side))
        if not count:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        region = ndimage.binary_fill_holes(labels == sizes.argmax())
        if region.sum() * section.pixel_um**2 < min_area_um2:
            continue
        piece = _split_outline(region, depth, empty, scanned, section, min_line_um)
        if piece is not None:
            pieces.append((region.sum(), piece))
    pieces.sort(key=lambda item: -item[0])
    return [
        CorticalPiece(f"hemisphere_{index + 1}", *parts)
        for index, (_, parts) in enumerate(pieces)
    ]


def _foreign_tissue(
    extended: np.ndarray, gap_um: np.ndarray, reach_um: float
) -> np.ndarray:
    """Find tissue outside the atlas that is not a slightly misplaced surface.

    A surface error tapers off, whereas a neighbouring section touching this
    one continues beyond the reach. Such parts are removed with a margin.
    """
    thick = extended & (gap_um > 0.4 * reach_um)
    labels, count = ndimage.label(thick)
    if not count:
        return np.zeros_like(extended)
    furthest = ndimage.maximum(gap_um, labels, np.arange(1, count + 1))
    foreign = np.isin(labels, np.flatnonzero(furthest >= 0.93 * reach_um) + 1)
    if not foreign.any():
        return foreign
    pixel = float(gap_um[gap_um > 0].min())
    margin = ndimage.distance_transform_edt(~foreign) * pixel
    result: np.ndarray = margin <= 0.6 * reach_um
    return result


def _pixel_centres(section: SectionMap) -> np.ndarray:
    ny, nx = section.parcels.shape
    ys, xs = np.mgrid[0:ny, 0:nx]
    centres: np.ndarray = (np.stack([xs, ys], -1) + 0.5) * section.pixel_um
    shifted: np.ndarray = centres + np.array(section.lower_um)
    return shifted


def _resample(mask: TissueMask, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the coarse tissue mask to the map; scanned by nearest pixel."""
    position = (centres - np.array(mask.lower_um)) / mask.pixel_um - 0.5
    where = [position[..., 1], position[..., 0]]
    soft = ndimage.gaussian_filter(mask.tissue.astype(np.float32), 0.7)
    tissue = ndimage.map_coordinates(soft, where, order=1, mode="nearest") > 0.5
    scanned = ndimage.map_coordinates(
        mask.scanned.astype(np.uint8), where, order=0, mode="nearest"
    )
    return tissue, scanned.astype(bool)


def _inside(polygons: list[Polygon], section: SectionMap) -> np.ndarray:
    """Return the map pixels whose centre lies in one of the polygons."""
    centres = _pixel_centres(section)
    inside = np.zeros(section.parcels.shape, dtype=bool)
    for polygon in polygons:
        inside |= contains_xy(polygon, centres[..., 0], centres[..., 1])
    return inside


def _smooth(region: np.ndarray) -> np.ndarray:
    """Remove pixel steps and hair-thin bridges."""
    smoothed: np.ndarray = ndimage.gaussian_filter(region.astype(np.float32), 2.0) > 0.5
    return smoothed


def _split_outline(
    region: np.ndarray,
    depth: np.ndarray,
    empty: np.ndarray,
    scanned: np.ndarray,
    section: SectionMap,
    min_line_um: float,
) -> tuple[Any, ...] | None:
    """Divide the outline of a cortex mask into its pial and deep parts.

    A vertex is pial when the atlas puts it at the surface, or when nothing
    lies beyond it. The second rule covers an atlas surface that was trimmed to
    the tissue, and the medial surface of hemisections.
    """
    padded = np.pad(region, 1).astype(np.float32)
    outline = max(measure.find_contours(padded, 0.5), key=len)[:-1] - 1
    # Resample to about one vertex per 20 um and smooth along the outline.
    outline = ndimage.gaussian_filter1d(outline, 2.0, axis=0, mode="wrap")[::2]
    rows = np.clip(np.round(outline[:, 0]).astype(int), 0, region.shape[0] - 1)
    columns = np.clip(np.round(outline[:, 1]).astype(int), 0, region.shape[1] - 1)
    value = depth[rows, columns]
    xy = (outline[:, ::-1] + 0.5) * section.pixel_um + np.array(section.lower_um)
    exposed = empty[rows, columns] * section.pixel_um <= EXPOSED_UM
    surface = (value <= PIAL_DEPTH) | (exposed & (value < 0.6))
    pial_index = _longest_run(surface, xy)
    deep_index = _longest_run(value >= WHITE_MATTER_DEPTH, xy)
    if pial_index is None or LineString(xy[pial_index]).length < min_line_um:
        return None
    white_matter = None
    if deep_index is not None and LineString(xy[deep_index]).length >= min_line_um:
        white_matter = LineString(xy[deep_index]).simplify(2.0)
    estimated = ~scanned[rows, columns][pial_index]
    pial = xy[pial_index]
    ribbon = Polygon(xy).buffer(0)
    if not isinstance(ribbon, Polygon):
        ribbon = max(ribbon.geoms, key=lambda part: part.area)
    return (
        ribbon,
        LineString(pial).simplify(2.0),
        white_matter,
        pial[estimated],
        pial[~estimated],
    )


def _longest_run(
    selected: np.ndarray, xy: np.ndarray, *, bridge_um: float = 300.0
) -> np.ndarray | None:
    """Return the longest stretch of a closed outline, bridging small gaps."""
    if not selected.any():
        return None
    if selected.all():
        return np.arange(len(selected))
    step = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    start = int(np.flatnonzero(selected & ~np.roll(selected, 1))[0])
    order = np.roll(np.arange(len(selected)), -start)
    labels, _ = ndimage.label(selected[order])
    runs = [
        (int(where[0].start), int(where[0].stop))
        for where in ndimage.find_objects(labels)
    ]
    length = np.r_[0.0, np.cumsum(step[order])]
    merged = [runs[0]]
    for first, last in runs[1:]:
        if length[first] - length[merged[-1][1] - 1] <= bridge_um:
            merged[-1] = (merged[-1][0], last)
        else:
            merged.append((first, last))
    # The outline is closed, so the last run may continue in the first one.
    if len(merged) > 1 and length[-1] - length[merged[-1][1] - 1] <= bridge_um:
        first, _ = merged.pop()
        merged[0] = (first - len(selected), merged[0][1])
    begin, end = max(
        merged, key=lambda run: length[run[1] - 1] - _wrapped(length, run[0])
    )
    result: np.ndarray = order[np.arange(begin, end) % len(selected)]
    return result


def _wrapped(length: np.ndarray, index: int) -> float:
    """Return the path length at an index that may be negative."""
    if index >= 0:
        return float(length[index])
    return float(length[index + len(length) - 1] - length[-1])


def pial_is_estimated(
    pieces: list[CorticalPiece], xy_um: np.ndarray, is_cortex: np.ndarray
) -> np.ndarray:
    """Mark cortical cells whose nearest pial point comes from the atlas.

    Args:
        pieces: Cortex of the section.
        xy_um: ``(n, 2)`` cell positions.
        is_cortex: ``(n,)`` cells to consider.

    Returns:
        ``(n,)`` booleans.
    """
    out = np.zeros(len(xy_um), dtype=bool)
    estimated = [piece.pial_estimated for piece in pieces if len(piece.pial_estimated)]
    if not estimated or not is_cortex.any():
        return out
    points = xy_um[is_cortex]
    distance = cKDTree(np.concatenate(estimated)).query(points)[0]
    measured = np.concatenate([piece.pial_measured for piece in pieces])
    other = (
        cKDTree(measured).query(points)[0]
        if len(measured)
        else np.full(len(points), np.inf)
    )
    out[is_cortex] = distance < other
    return out


def cortical_annotations(
    pieces: list[CorticalPiece],
    section: SectionMap,
    atlas: CcfAtlas,
    mask: TissueMask,
    flagged: Sequence[FlaggedArea] = (),
) -> dict[str, Any]:
    """Return the cortical-depth annotation file of a section.

    Args:
        pieces: Cortex of the section.
        section: Region map, for the brain and fibre-tract areas.
        atlas: Atlas terms.
        mask: Tissue outline.
        flagged: Areas whose cells get no depth. The ribbon runs through them,
            so that they do not distort the depth of the cortex around them.

    Returns:
        GeoJSON with pial, white-matter and ribbon features per hemisphere,
        the areas that separate white matter from other brain tissue, and the
        flagged areas. The
        brain area ends where the tissue does, because other stages use it as
        the tissue: empty glass would look like tissue without transcripts.
    """
    features = []

    def add(shape: Any, role: str, piece: CorticalPiece | None, **extra: Any) -> None:
        properties = {"role": role, "source": "allen_ccf", **extra}
        if piece is not None:
            properties["tissue_piece_id"] = piece.piece_id
        features.append(
            {"type": "Feature", "geometry": mapping(shape), "properties": properties}
        )

    for piece in pieces:
        count = len(piece.pial_estimated) + len(piece.pial_measured)
        add(
            piece.pial,
            "pial_boundary",
            piece,
            estimated_fraction=round(len(piece.pial_estimated) / count, 3),
        )
        if piece.white_matter is not None:
            add(piece.white_matter, "gray_white_boundary", piece)
        add(piece.ribbon, "cortical_ribbon", piece)
    lower = np.array(section.lower_um)
    # One mask pixel wider, so that the outermost cells stay inside.
    near = replace(mask, tissue=ndimage.binary_dilation(mask.tissue))
    tissue = _resample(near, _pixel_centres(section))[0]
    category = atlas.terms["category"]
    fibres = category.index[category == "fiber tracts"].to_numpy()
    for role, region in (
        ("atlas_brain", section.parcels > 0),
        ("atlas_fiber_tracts", np.isin(section.parcels, fibres)),
    ):
        if role == "atlas_brain":
            # Cortex just outside the atlas surface belongs to the brain too.
            region = region | _inside([piece.ribbon for piece in pieces], section)
        shape = polygonise(region & tissue, 2000.0, section.pixel_um)
        if shape is not None:
            add(translate(shape.simplify(5.0), *map(float, lower)), role, None)
    features.extend(flagged_features(flagged))
    return {"type": "FeatureCollection", "features": features}
