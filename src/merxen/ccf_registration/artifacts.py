"""Find folds, damage, debris and pieces of other sections.

Such areas have no meaningful place in the atlas. They are found after a first
fit, left out of the second one, and get a reason instead of a region. Every
rule compares a section with itself or with the atlas, so none depends on the
platform's intensity scale or cell density:

* ``fold`` and ``debris``: the nuclear image is brighter than the nuclei there
  explain. Two layers of tissue blur into a bright haze that still holds cells;
  a fibre or a particle is far brighter and hides them.
* ``altered_tissue``: the cell types fit neither this place in the atlas nor
  any other nearby, as in a scar, a lesion or a flap of loose tissue.
* ``extra_tissue``: a separate piece that lies outside the fitted brain.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from scipy import ndimage
from shapely import contains_xy
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.geometry.base import BaseGeometry

from merxen.ccf_registration.atlas import CcfAtlas
from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.density import TypeVolumes
from merxen.ccf_registration.fit import SectionFit, section_to_ccf
from merxen.ccf_registration.section_image import SectionImage
from merxen.ccf_registration.section_map import polygonise

PIXEL_UM = 10.0
MANUAL = "manual"
# In order of precedence where areas overlap.
REASONS = (MANUAL, "extra_tissue", "debris", "fold", "altered_tissue")

# Limits in robust standard deviations of the section's own unexplained
# brightness. Tuned on six sections against the marks of two reviewers.
DEBRIS_BRIGHTNESS = 5.0
FOLD_BRIGHTNESS = 2.5
FOLD_MEDIAN_BRIGHTNESS = 3.5
# Log-likelihood per cell (nats) below what the atlas composition predicts.
# Lesions and loose flaps reached -2.7 to -5.1, intact tissue never -2.1.
MISMATCH_CORE = -2.3
FITS_NEARBY = -0.5
# More than this share of the section is a wrong match, not altered tissue.
MAX_ALTERED_SHARE = 0.2


@dataclass(frozen=True)
class FlaggedArea:
    """Part of a section that gets no region and no cortical depth.

    Attributes:
        reason: One of ``REASONS``.
        shape: Outline in section microns.
    """

    reason: str
    shape: Polygon | MultiPolygon = field(repr=False)

    def contains(self, xy_um: np.ndarray) -> np.ndarray:
        """Return which ``(n, 2)`` points lie inside."""
        left, low, right, high = self.shape.bounds
        x, y = xy_um[:, 0], xy_um[:, 1]
        # Transcripts come in millions and an area is small.
        inside: np.ndarray = (x >= left) & (x <= right) & (y >= low) & (y <= high)
        near = np.flatnonzero(inside)
        inside[near] = contains_xy(self.shape, x[near], y[near])
        return inside


def polygonal(shape: BaseGeometry) -> Polygon | MultiPolygon | None:
    """Return the area of a geometry without lines and points, if any."""
    parts = [
        part
        for part in getattr(shape, "geoms", [shape])
        if isinstance(part, Polygon) and part.area > 0
    ]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def flagged_features(areas: Sequence[FlaggedArea]) -> list[dict[str, Any]]:
    """Return the areas as GeoJSON features in section microns."""
    return [
        {
            "type": "Feature",
            "geometry": mapping(area.shape),
            "properties": {
                "role": "flagged_tissue",
                "source": "allen_ccf",
                "reason": area.reason,
                "area_mm2": round(area.shape.area / 1e6, 4),
            },
        }
        for area in areas
    ]


def flag_points(areas: Sequence[FlaggedArea], xy_um: np.ndarray) -> np.ndarray:
    """Return the reason that applies to each point, ``""`` for none."""
    out = np.full(len(xy_um), "", dtype=object)
    for area in sorted(areas, key=lambda item: -REASONS.index(item.reason)):
        out[area.contains(xy_um)] = area.reason
    return out


@dataclass(frozen=True)
class _Raster:
    """Cells of a section on a fine grid."""

    lower: np.ndarray
    shape: tuple[int, int]
    index: np.ndarray
    counts: np.ndarray
    typical: float
    covered: np.ndarray

    @classmethod
    def build(cls, xy_um: np.ndarray, margin_um: float = 150.0) -> _Raster:
        lower = xy_um.min(0) - margin_um
        nx, ny = np.ceil((xy_um.max(0) + margin_um - lower) / PIXEL_UM).astype(int)
        index = np.floor((xy_um - lower) / PIXEL_UM).astype(int)
        counts = np.zeros((ny, nx), dtype=np.float32)
        np.add.at(counts, (index[:, 1], index[:, 0]), 1.0)
        density = _blur(counts, 25.0)
        typical = float(np.median(density[index[:, 1], index[:, 0]]))
        covered = ndimage.binary_closing(density > 0.12 * typical, iterations=3)
        return cls(lower, (int(ny), int(nx)), index, counts, typical, covered)

    def add(self, values: np.ndarray) -> np.ndarray:
        """Sum a value per cell into the pixels."""
        out = np.zeros(self.shape, dtype=np.float32)
        np.add.at(out, (self.index[:, 1], self.index[:, 0]), values.astype(np.float32))
        return out

    def covered_sharply(self) -> np.ndarray:
        """Return the tissue without closing the gap to a neighbouring piece.

        The blur spans about five cells, so that sparse cells do not look like
        many small pieces.
        """
        cells_per_um2 = self.typical / PIXEL_UM**2
        sigma = max(15.0, float(np.sqrt(5.0 / (4 * np.pi * cells_per_um2))))
        covered: np.ndarray = _blur(self.counts, sigma) > 0.08 * self.typical
        return covered

    def at_cells(self, image: np.ndarray) -> np.ndarray:
        """Read a raster at the cells."""
        values: np.ndarray = image[self.index[:, 1], self.index[:, 0]]
        return values

    def centres(self) -> np.ndarray:
        """Return the ``(ny * nx, 2)`` pixel centres in section microns."""
        ys, xs = np.mgrid[0 : self.shape[0], 0 : self.shape[1]]
        flat = np.stack([xs, ys], -1).reshape(-1, 2)
        points: np.ndarray = (flat + 0.5) * PIXEL_UM + self.lower
        return points

    def outline(self, region: np.ndarray) -> Polygon | MultiPolygon | None:
        """Trace a region in section microns."""
        shape = polygonise(region, 400.0, PIXEL_UM)
        if shape is None:
            return None
        moved: Polygon | MultiPolygon = translate(
            shape.simplify(3.0), *map(float, self.lower)
        )
        return moved


def find_artifacts(
    xy_um: np.ndarray,
    subclass: np.ndarray,
    fit: SectionFit,
    volumes: TypeVolumes,
    atlas: CcfAtlas,
    image: SectionImage | None,
) -> list[FlaggedArea]:
    """Find folds, debris and altered tissue of a fitted section.

    Args:
        xy_um: ``(n, 2)`` cell positions.
        subclass: ``(n,)`` cell types.
        fit: First fit of the section.
        volumes: Reference cell types per position.
        atlas: Atlas volumes.
        image: Nuclear image; without it folds and debris stay unknown.

    Returns:
        The areas, in no particular order.
    """
    raster = _Raster.build(xy_um)
    tissue = ndimage.binary_fill_holes(raster.covered)
    ccf = section_to_ccf(fit, raster.centres())
    regions: list[tuple[str, np.ndarray]] = []
    if image is not None:
        parcels = atlas.parcel_at(ccf).reshape(raster.shape)
        category = atlas.terms["category"]
        fibres = np.isin(parcels, category.index[category == "fiber tracts"])
        regions += _bright_areas(raster, tissue, subclass, image, fibres)
    regions += _altered_areas(raster, tissue, xy_um, subclass, fit, volumes)
    areas = []
    for reason, region in regions:
        shape = raster.outline(region)
        if shape is not None:
            areas.append(FlaggedArea(reason, shape))
    return areas


def find_loose_pieces(
    xy_um: np.ndarray,
    *,
    bridges_um: Sequence[float] = (40.0, 70.0, 100.0),
    max_share: float = 0.15,
    min_area_um2: float = 10000.0,
) -> list[FlaggedArea]:
    """Find small pieces that touch the section by a narrow bridge or less.

    Args:
        xy_um: ``(n, 2)`` cell positions.
        bridges_um: Contacts up to twice this width do not join two pieces, and
            thinner sheets, such as lifted meninges, are no pieces. A wider
            limit separates broader contacts but overlooks thinner pieces, so
            several are tried.
        max_share: Larger pieces, relative to the largest, belong to the brain.
        min_area_um2: Smaller pieces are ignored.

    Returns:
        Candidates for ``extra_tissue``. Whether they belong to the brain is
        for ``lies_outside_brain`` to decide, after a fit without them.
    """
    raster = _Raster.build(xy_um)
    # Sharper than ``covered``, which closes the gap to a neighbouring section.
    covered = raster.covered_sharply()
    # Holes are sparse layers, but the space behind a strip is no hole of it.
    holes = ndimage.binary_fill_holes(covered) & ~covered
    labels, _ = ndimage.label(holes)
    covered |= holes & (np.bincount(labels.ravel())[labels] * PIXEL_UM**2 < 20000.0)
    pieces = np.zeros(raster.shape, dtype=bool)
    for bridge in bridges_um:
        cores, _ = ndimage.label(ndimage.binary_opening(covered, _disk(bridge)))
        sizes = np.bincount(cores.ravel()) * PIXEL_UM**2
        sizes[0] = 0
        small = np.flatnonzero(
            (sizes >= min_area_um2) & (sizes < max_share * sizes.max())
        )
        if not len(small):
            continue
        distance, nearest = ndimage.distance_transform_edt(
            cores == 0, return_indices=True
        )
        owner = cores[nearest[0], nearest[1]]
        reached = covered & (distance * PIXEL_UM <= 2 * bridge)
        pieces |= reached & np.isin(owner, small)
    out = []
    for part in _parts(pieces, min_area_um2):
        shape = raster.outline(ndimage.binary_dilation(part))
        if shape is not None:
            out.append(FlaggedArea("extra_tissue", shape))
    return out


def lies_outside_brain(
    piece: FlaggedArea, xy_um: np.ndarray, fit: SectionFit, atlas: CcfAtlas
) -> bool:
    """Tell whether most cells of a piece lie outside the atlas brain.

    Args:
        piece: Piece the fit did not see.
        xy_um: Cell positions.
        fit: Fit without the piece.
        atlas: Atlas volumes.
    """
    inside = piece.contains(xy_um)
    if not inside.any():
        return True
    parcels = atlas.parcel_at(section_to_ccf(fit, xy_um[inside]))
    return bool((parcels > 0).mean() < 0.5)


def grow_outside_brain(
    pieces: Sequence[FlaggedArea],
    xy_um: np.ndarray,
    fit: SectionFit,
    atlas: CcfAtlas,
    *,
    margin_um: float = 40.0,
) -> list[FlaggedArea]:
    """Extend loose pieces over the tissue outside the brain that they touch.

    A neighbouring section is thin at its ends and may touch this one, so only
    its middle stands out as a piece of its own.

    Args:
        pieces: Pieces outside the brain, all with the same reason.
        xy_um: Cell positions, those of the pieces included.
        fit: Fit without the pieces.
        atlas: Atlas volumes.
        margin_um: Tissue closer to the atlas brain than this may belong to it.

    Returns:
        One area per connected part, so pieces that meet become one.
    """
    raster = _Raster.build(xy_um)
    centres = raster.centres()
    parcels = atlas.parcel_at(section_to_ccf(fit, centres)).reshape(raster.shape)
    distance = ndimage.distance_transform_edt(parcels == 0) * PIXEL_UM
    seed = np.zeros(raster.shape, dtype=bool)
    for piece in pieces:
        seed |= piece.contains(centres).reshape(raster.shape)
    loose = seed | (raster.covered_sharply() & (distance > margin_um))
    labels, _ = ndimage.label(loose)
    grown = []
    # No rim is added: it would become part of the next seed and creep outwards.
    for label in np.setdiff1d(labels[seed], 0):
        shape = raster.outline(labels == label)
        if shape is not None:
            grown.append(FlaggedArea(pieces[0].reason, shape))
    return grown


def _blur(values: np.ndarray, sigma_um: float) -> np.ndarray:
    blurred: np.ndarray = ndimage.gaussian_filter(
        values.astype(np.float32), sigma_um / PIXEL_UM
    )
    return blurred


def _disk(radius_um: float) -> np.ndarray:
    radius = round(radius_um / PIXEL_UM)
    ys, xs = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    inside: np.ndarray = xs**2 + ys**2 <= (radius + 0.3) ** 2
    return inside


def _robust(values: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Scale to the median and spread of ``where``; far below zero elsewhere."""
    middle = np.median(values[where])
    spread = 1.4826 * np.median(np.abs(values[where] - middle))
    scaled: np.ndarray = np.where(where, (values - middle) / max(spread, 1e-6), -99.0)
    return scaled


def _parts(region: np.ndarray, min_area_um2: float) -> list[np.ndarray]:
    """Return the connected parts of a region above a size."""
    labels, count = ndimage.label(region)
    sizes = np.bincount(labels.ravel())
    return [
        labels == label
        for label in range(1, count + 1)
        if sizes[label] * PIXEL_UM**2 >= min_area_um2
    ]


def _bright_areas(
    raster: _Raster,
    tissue: np.ndarray,
    subclass: np.ndarray,
    image: SectionImage,
    fibres: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    """Find where the image is brighter than the nuclei explain."""
    excess = _unexplained_brightness(raster, tissue, subclass, image)
    density = _blur(raster.counts, 25.0) / raster.typical
    found: list[tuple[str, np.ndarray]] = []
    # Fibres are narrow and very bright.
    sharp = ndimage.binary_opening(
        _robust(excess, tissue) > DEBRIS_BRIGHTNESS, _disk(12.0)
    )
    debris = np.zeros(raster.shape, dtype=bool)
    for part in _parts(ndimage.binary_closing(sharp, _disk(30.0)), 5000.0):
        # The densest cell layers are bright because they are full of nuclei.
        if np.median(density[part]) < 1.5:
            debris |= part
    # Folds are a broad, fainter haze. Capped, so that it is not the halo of a
    # fibre: a bright spot counts no more than the haze around it.
    scale = np.median(np.abs(excess[tissue] - np.median(excess[tissue]))) * 1.4826
    capped = np.minimum(excess, DEBRIS_BRIGHTNESS * scale)
    weight = np.maximum(_blur(tissue, 40.0), 0.3)
    broad = _robust(_blur(capped, 40.0) / weight, tissue)
    haze = ndimage.binary_opening(broad > FOLD_BRIGHTNESS, _disk(40.0))
    for part in _parts(ndimage.binary_closing(haze, _disk(30.0)), 20000.0):
        if (
            np.median(broad[part]) < FOLD_MEDIAN_BRIGHTNESS
            or np.median(density[part]) < 0.7
            or fibres[part].mean() > 0.5
            or debris[part].mean() > 0.3
        ):
            continue
        # Up to the tissue edge: a fold starts at the surface.
        filled = ndimage.binary_closing(part | ~tissue, _disk(60.0)) & tissue
        near = ndimage.binary_dilation(part, _disk(60.0))
        fold = (filled & near) | part
        found.append(("fold", fold))
        # A bright spot in the haze is part of the fold.
        debris &= ~fold
    found += [
        ("debris", ndimage.binary_dilation(part)) for part in _parts(debris, 5000.0)
    ]
    return found


def _unexplained_brightness(
    raster: _Raster,
    tissue: np.ndarray,
    subclass: np.ndarray,
    image: SectionImage,
) -> np.ndarray:
    """Return the log2 brightness beyond that of the nuclei present.

    The lower quartile of a 25 um window is the light between nuclei, which
    out-of-focus material raises.
    """
    window = max(3, round(25.0 / image.um_per_px) | 1)
    between = ndimage.percentile_filter(
        image.values.astype(np.float32), 25, size=window
    )
    position = (raster.centres() - np.array(image.origin_um)) / image.um_per_px - 0.5
    light = ndimage.map_coordinates(
        between, [position[:, 1], position[:, 0]], order=1, cval=0
    ).reshape(raster.shape)
    # Local reference level; capped, so that a large fibre does not raise it.
    cap = np.percentile(light[tissue], 98)
    level = _blur(np.where(tissue, np.minimum(light, cap), 0), 400.0)
    level /= np.maximum(_blur(tissue, 400.0), 0.05)
    bright = np.log2((_blur(light, 10.0) + 1) / (level + 1))
    # Nuclei light up their surroundings: the highest density nearby counts.
    density = _blur(raster.counts, 20.0)
    density = np.maximum(
        density, 0.6 * ndimage.maximum_filter(density, footprint=_disk(30.0))
    )
    edges = np.unique(
        np.quantile(
            density[tissue],
            np.r_[np.linspace(0, 0.95, 20), 0.965, 0.98, 0.99, 0.995, 1.0],
        )
    )
    bins = np.clip(np.digitize(density, edges[1:-1]), 0, max(len(edges) - 2, 0))
    used = np.unique(bins[tissue])
    typical = [np.median(bright[tissue & (bins == label)]) for label in used]
    middle = [np.median(density[tissue & (bins == label)]) for label in used]
    explained = np.interp(density, middle, np.maximum.accumulate(typical))
    explained = np.maximum(explained, _brightness_of_types(raster, subclass, bright))
    excess: np.ndarray = np.where(tissue, bright - explained, 0.0)
    return excess


def _brightness_of_types(
    raster: _Raster, subclass: np.ndarray, bright: np.ndarray
) -> np.ndarray:
    """Return how bright the cell types nearby usually are in this section.

    Granule and pyramidal cells are packed so tightly that few are segmented
    apart; their density understates the light they give.
    """
    values = raster.at_cells(bright)
    names, codes, counts = np.unique(subclass, return_inverse=True, return_counts=True)
    spread = 1.4826 * np.median(np.abs(values - np.median(values)))
    usual = np.full(len(names), np.nan)
    for code in np.flatnonzero(counts >= 50):
        own = values[codes == code]
        packed = np.median(own) > np.median(values) + 2 * spread
        usual[code] = np.quantile(own, 0.9 if packed else 0.5)
    known = np.isfinite(usual[codes])
    total = _blur(raster.add(np.where(known, usual[codes], 0.0)), 25.0)
    weight = _blur(raster.add(known), 25.0)
    enough = weight > 0.02 * max(raster.typical, 1e-6)
    mean = np.where(enough, total / np.maximum(weight, 1e-6), -np.inf)
    result: np.ndarray = ndimage.maximum_filter(mean, footprint=_disk(30.0))
    return result


def _altered_areas(
    raster: _Raster,
    tissue: np.ndarray,
    xy_um: np.ndarray,
    subclass: np.ndarray,
    fit: SectionFit,
    volumes: TypeVolumes,
) -> list[tuple[str, np.ndarray]]:
    """Find where the cell types fit no place of the atlas nearby."""
    volumes = _broad_types(volumes)
    code = {name: index for index, name in enumerate(volumes.types)}
    codes = np.array(
        [code.get(_broad_type(name), -1) for name in subclass], dtype=np.int64
    )
    typed = codes >= 0
    points, codes = xy_um[typed], codes[typed]
    surplus = np.zeros(len(xy_um), dtype=np.float32)
    surplus[typed] = _type_surplus(volumes, section_to_ccf(fit, points), codes)[0]
    weight = _blur(raster.add(typed), 60.0) + 0.1 * raster.typical
    mean = np.where(tissue, _blur(raster.add(surplus), 60.0) / weight, 0.0)
    found: list[tuple[str, np.ndarray]] = []
    done = np.zeros(raster.shape, dtype=bool)
    cores = _parts(mean < MISMATCH_CORE, 1000.0)
    for core in sorted(cores, key=lambda part: float(mean[part].min())):
        if (done & core).any():
            continue
        # The signal is blurred: the border lies where it falls to one half.
        labels, _ = ndimage.label((mean < 0.5 * mean[core].min()) & ~done)
        # In the strongest areas that is inside the core.
        part = np.isin(labels, np.setdiff1d(labels[core], 0))
        inside = raster.at_cells(part)[typed]
        if part.sum() * PIXEL_UM**2 >= 20000.0 and not _fits_nearby(
            points[inside], codes[inside], fit, volumes
        ):
            found.append(("altered_tissue", part))
            done |= ndimage.binary_dilation(part, _disk(20.0))
    if sum(part.sum() for _, part in found) > MAX_ALTERED_SHARE * tissue.sum():
        return []
    return found


def _fits_nearby(
    xy_um: np.ndarray, codes: np.ndarray, fit: SectionFit, volumes: TypeVolumes
) -> bool:
    """Tell whether cells fit the atlas after a shift: a misplaced region."""
    if len(xy_um) > 2000:
        xy_um, codes = xy_um[:: len(xy_um) // 2000], codes[:: len(codes) // 2000]
    for radius in (100.0, 200.0, 300.0):
        for angle in np.arange(0, 2 * np.pi, np.pi / 6):
            shift = radius * np.array([np.cos(angle), np.sin(angle)])
            moved = section_to_ccf(fit, xy_um + shift)
            values, inside = _type_surplus(volumes, moved, codes)
            if inside.mean() > 0.9 and values[inside].mean() > FITS_NEARBY:
                return True
    return False


def _broad_type(name: str) -> str:
    """Reduce a neuronal subclass to its transmitter.

    Neighbouring neuronal subclasses are easily confused; a lesion shows in
    the balance of neurons and the various other cells.
    """
    last = name.rsplit(" ", 1)[-1]
    return name if last == "NN" else last


def _broad_types(volumes: TypeVolumes) -> TypeVolumes:
    names = [_broad_type(name) for name in volumes.types]
    types = sorted(set(names))
    index = torch.as_tensor(
        [types.index(name) for name in names], device=volumes.prob.device
    )
    prob = torch.zeros((len(types), *volumes.prob.shape[1:]), device=index.device)
    for code, target in enumerate(index.tolist()):
        prob[target] += volumes.prob[code].float()
    background = torch.zeros(len(types), device=index.device)
    background.index_add_(0, index, volumes.background.float().to(index.device))
    return replace(volumes, types=types, prob=prob, background=background)


def _type_surplus(
    volumes: TypeVolumes, ccf_mm: np.ndarray, codes: np.ndarray, chunk: int = 50000
) -> tuple[np.ndarray, np.ndarray]:
    """Compare each cell with the atlas composition at a place.

    Returns:
        The log-likelihood of each cell minus its expectation there, and which
        places lie inside the brain.
    """
    points = ccf_mm.copy()
    points[:, 2] = np.abs(points[:, 2] - CCF_MIDLINE_ML_MM)
    limit = np.array(volumes.prob.shape[1:]) - 1
    voxels = np.clip(np.floor(points / volumes.voxel_mm).astype(np.int64), 0, limit)
    out = np.zeros(len(codes), dtype=np.float32)
    inside = np.zeros(len(codes), dtype=bool)
    device = volumes.prob.device
    for start in range(0, len(codes), chunk):
        part = slice(start, start + chunk)
        ap, dv, ml = torch.as_tensor(voxels[part].T, device=device)
        prob = volumes.prob[:, ap, dv, ml].float()
        inside[part] = (prob.sum(0) > 0.5).cpu().numpy()
        prob = prob.clamp(min=1e-5)
        prob = prob / prob.sum(0)
        log = prob.log()
        own = log.gather(0, torch.as_tensor(codes[part], device=device)[None])[0]
        out[part] = (own - (prob * log).sum(0)).cpu().numpy()
    return out, inside
