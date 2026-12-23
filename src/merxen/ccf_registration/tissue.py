"""Tissue outline of a section and the parts of it cut by the scan edge."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class TissueMask:
    """Raster outline of a section.

    Attributes:
        tissue: ``(ny, nx)`` true inside the section, holes filled.
        scanned: ``(ny, nx)`` true where missing cells mean missing tissue.
        lower_um: ``(x, y)`` of the outer corner of pixel ``(0, 0)``.
        pixel_um: Pixel edge.
    """

    tissue: np.ndarray
    scanned: np.ndarray
    lower_um: tuple[float, float]
    pixel_um: float

    def centres_um(self) -> np.ndarray:
        """Return the ``(ny, nx, 2)`` pixel centres in section microns."""
        ny, nx = self.tissue.shape
        ys, xs = np.mgrid[0:ny, 0:nx]
        centres: np.ndarray = (np.stack([xs, ys], -1) + 0.5) * self.pixel_um
        shifted: np.ndarray = centres + np.array(self.lower_um)
        return shifted

    def cut_edge(self, reach_um: float = 60.0) -> np.ndarray:
        """Return the tissue pixels whose nearest outside is unscanned."""
        reach = max(1, round(reach_um / self.pixel_um))
        near = ndimage.binary_dilation(~self.scanned, iterations=reach)
        rim = self.tissue & ~ndimage.binary_erosion(self.tissue)
        edge: np.ndarray = rim & near
        return edge

    def cut_fraction(self) -> float:
        """Return the share of the tissue outline that lies on a cut."""
        everywhere = replace(self, scanned=np.zeros_like(self.scanned))
        return float(self.cut_edge().sum() / max(1, everywhere.cut_edge().sum()))


def build_tissue_mask(
    xy_um: np.ndarray,
    *,
    image: np.ndarray | None = None,
    image_um: float = 1.0,
    image_origin_um: tuple[float, float] = (0.0, 0.0),
    pixel_um: float = 25.0,
    margin_um: float = 1000.0,
    min_piece_fraction: float = 0.03,
    closing_um: float = 25.0,
    zero_is_unscanned: bool = False,
    cut_gap_um: float = 45.0,
    min_cut_um: float = 300.0,
) -> TissueMask:
    """Outline the tissue from cell positions and find scan-edge cuts.

    Two kinds of cut are found. Tissue that runs along a straight line at the
    limit of all cells was cut by the scan area. Where the platform leaves
    unscanned pixels at exactly zero (MERSCOPE), tissue that borders such
    pixels directly was cut as well. Xenium stores zeros for ordinary
    background too, so there only the first rule applies.

    Args:
        xy_um: Cell positions in microns.
        image: Nuclear image, or ``None``.
        image_um: Microns per image pixel.
        image_origin_um: Section ``(x, y)`` of the image's outer corner.
        pixel_um: Pixel edge of the mask.
        margin_um: Width added around the cells.
        min_piece_fraction: Smaller pieces, relative to the largest, are dropped.
        closing_um: Gaps up to twice this width are closed. A neighbouring
            section can lie 100 um away, so keep it small.
        zero_is_unscanned: Whether exact zeros of ``image`` were never imaged.
        cut_gap_um: Largest distance between tissue and unscanned area at a cut.
        min_cut_um: Shorter contacts are not regarded as cuts.

    Returns:
        The mask.
    """
    lower = np.floor((xy_um.min(0) - margin_um) / pixel_um) * pixel_um
    shape_xy = np.ceil((xy_um.max(0) + margin_um - lower) / pixel_um).astype(int)
    tissue = _cell_area(xy_um, lower, shape_xy[::-1], pixel_um, closing_um)
    labels, count = ndimage.label(tissue)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        tissue = np.isin(
            labels, np.flatnonzero(sizes >= min_piece_fraction * sizes.max())
        )
    rim = tissue & ~ndimage.binary_erosion(tissue)
    cut = np.zeros_like(tissue)
    for axis, sign in ((0, -1), (0, 1), (1, -1), (1, 1)):
        ranges = _straight_limits(xy_um, axis, sign)
        centres = (np.argwhere(rim)[:, ::-1] + 0.5) * pixel_um + lower
        limit = (xy_um[:, axis] * sign).max()
        close = limit - centres[:, axis] * sign <= 3 * pixel_um
        along = centres[:, 1 - axis]
        within = np.zeros(len(centres), dtype=bool)
        for start, stop in ranges:
            within |= (along >= start) & (along <= stop)
        cut[tuple(np.argwhere(rim)[close & within].T)] = True
    if image is not None and zero_is_unscanned:
        imaged = _imaged_area(
            image,
            image_um,
            tissue.shape,
            lower - np.array(image_origin_um),
            pixel_um,
        )
        cut |= _contact_cuts(
            tissue, rim, imaged, cut_gap_um / pixel_um, min_cut_um / pixel_um
        )
    scanned = np.ones_like(tissue)
    if cut.any():
        nearest = ndimage.distance_transform_edt(
            ~rim, return_distances=False, return_indices=True
        )
        scanned = tissue | ~cut[nearest[0], nearest[1]]
    return TissueMask(tissue, scanned, (float(lower[0]), float(lower[1])), pixel_um)


def mark_excluded(
    kept: TissueMask,
    whole: TissueMask,
    xy_um: np.ndarray,
    inside: Callable[[np.ndarray], np.ndarray],
    *,
    closing_um: float = 25.0,
) -> tuple[TissueMask, TissueMask]:
    """Mark where excluded cells lay as unknown instead of as empty glass.

    The scan limits come from all cells: the straight edge of a polygon is not
    a scan edge, and a real one stays where it is when cells are excluded.

    Args:
        kept: Mask of the cells outside the polygons.
        whole: Mask of all cells, with the same pixel edge.
        xy_um: Positions of all cells in microns.
        inside: Tells which ``(n, 2)`` points lie in an excluded polygon.
        closing_um: As in ``build_tissue_mask``.

    Returns:
        Two versions of ``kept``. In the first only the area beyond the scan
        limits is unscanned; in the second also the emptied area. Glass inside
        a polygon that never held cells stays scanned. Tissue that the polygons
        cut off from the rest is still tissue, however small it is.
    """
    ny, nx = kept.tissue.shape
    offset = np.subtract(kept.lower_um, whole.lower_um) / kept.pixel_um
    column, row = np.round(offset).astype(int)
    window = (slice(row, row + ny), slice(column, column + nx))
    area = _cell_area(
        xy_um,
        np.array(whole.lower_um),
        whole.tissue.shape,
        whole.pixel_um,
        closing_um,
    )[window]
    covered = inside(kept.centres_um().reshape(-1, 2)).reshape(ny, nx)
    lost = whole.tissue[window] & ~kept.tissue & ~covered
    # Not the slivers along the edge of a polygon.
    core = ndimage.binary_opening(lost, iterations=2)
    kept = replace(
        kept, tissue=kept.tissue | ndimage.binary_propagation(core, mask=lost)
    )
    emptied = area & ~kept.tissue & covered
    scanned = whole.scanned[window] | kept.tissue
    return replace(kept, scanned=scanned), replace(kept, scanned=scanned & ~emptied)


def _cell_area(
    xy_um: np.ndarray,
    lower: np.ndarray,
    shape: tuple[int, ...],
    pixel_um: float,
    closing_um: float,
) -> np.ndarray:
    """Return the pixels covered by cells, spaces between them included."""
    index = ((xy_um - lower) / pixel_um).astype(int)
    counts = np.zeros(shape)
    np.add.at(counts, (index[:, 1], index[:, 0]), 1.0)
    density = ndimage.gaussian_filter(counts, 30.0 / pixel_um)
    typical = np.median(density[index[:, 1], index[:, 0]])
    rough = density > 0.12 * typical
    closing = ndimage.iterate_structure(
        ndimage.generate_binary_structure(2, 1), max(1, round(closing_um / pixel_um))
    )
    rough = ndimage.binary_closing(rough, closing)
    filled: np.ndarray = ndimage.binary_fill_holes(rough)
    return filled


def _imaged_area(
    image: np.ndarray,
    image_um: float,
    shape: tuple[int, ...],
    lower: np.ndarray,
    pixel_um: float,
) -> np.ndarray:
    """Resample "pixel is not exactly zero" to the mask grid."""
    ys = ((np.arange(shape[0]) + 0.5) * pixel_um + lower[1]) / image_um
    xs = ((np.arange(shape[1]) + 0.5) * pixel_um + lower[0]) / image_um
    # Opening-by-size: single zero pixels are background noise, not gaps.
    filled = ndimage.binary_closing(image > 0, iterations=2)
    rows, columns = np.floor(ys).astype(int), np.floor(xs).astype(int)
    inside_y = (rows >= 0) & (rows < image.shape[0])
    inside_x = (columns >= 0) & (columns < image.shape[1])
    out = np.zeros(shape, dtype=bool)
    out[np.ix_(inside_y, inside_x)] = filled[np.ix_(rows[inside_y], columns[inside_x])]
    return out


def _straight_limits(
    xy_um: np.ndarray,
    axis: int,
    sign: int,
    *,
    bin_um: float = 100.0,
    tolerance_um: float = 25.0,
    min_length_um: float = 1000.0,
) -> list[tuple[float, float]]:
    """Find where the outermost cells lie on the limit of the scan area.

    A curved brain surface touches its bounding box only briefly: with a 4 mm
    radius it leaves a 25 um band after about 0.45 mm on either side, and its
    outermost cells spread evenly over that band. Cut tissue stays within it.

    Returns:
        ``(start, stop)`` ranges along the other axis in microns.
    """
    outward = xy_um[:, axis] * sign
    limit = outward.max()
    along = np.floor(xy_um[:, 1 - axis] / bin_um).astype(int)
    first = along.min()
    outermost = np.full(along.max() - first + 1, -np.inf)
    np.maximum.at(outermost, along - first, outward)
    straight = ndimage.binary_closing(limit - outermost <= tolerance_um, np.ones(4))
    labels, count = ndimage.label(straight)
    ranges = []
    for label in range(1, count + 1):
        bins = np.flatnonzero(labels == label)
        if len(bins) * bin_um >= min_length_um:
            start = float((bins[0] + first) * bin_um)
            ranges.append((start, float((bins[-1] + first + 1) * bin_um)))
    return ranges


def _contact_cuts(
    tissue: np.ndarray,
    rim: np.ndarray,
    imaged: np.ndarray,
    gap: float,
    min_length: float,
) -> np.ndarray:
    """Return rim pixels that directly border an area that was not imaged."""
    empty = ~imaged & ~tissue
    if not empty.any():
        return np.zeros_like(rim)
    contact = rim & (ndimage.distance_transform_edt(~empty) <= gap)
    # Bridge the steps of a tile staircase before measuring the length.
    joined = ndimage.binary_dilation(contact, np.ones((5, 5)))
    labels, _ = ndimage.label(joined, np.ones((3, 3)))
    lengths = np.bincount(labels[contact], minlength=labels.max() + 1)
    cut: np.ndarray = contact & (lengths[labels] >= min_length)
    return cut
