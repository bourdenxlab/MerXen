"""Full-tissue polygon construction from cortical boundary annotations."""

from __future__ import annotations

import logging

from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from merxen.cortical_depth.boundaries import (
    BoundaryAnnotations,
    BoundaryAnnotationSet,
)
from merxen.cortical_depth.ribbon import build_cortical_ribbon_polygon

LOGGER = logging.getLogger(__name__)

# Largest gap between the ends of a closed tissue edge, relative to its length.
MAX_CLOSING_SHARE = 0.05


def build_full_tissue_polygon(
    annotations: BoundaryAnnotationSet,
    *,
    require_tissue_edge: bool = True,
    allow_ribbon_fallback: bool = False,
) -> Polygon | MultiPolygon:
    """Build full tissue support from every pia and the shared tissue edge.

    Gray/white boundaries are internal cortical landmarks and are deliberately
    ignored. Piece polygons are unioned before every exclusion polygon is
    subtracted, so exclusions apply consistently across the full tissue.

    Lines of the CCF registration carry the atlas outline of the brain, which is
    the tissue. A closed tissue edge drawn around it wins. The pieces are not
    used: the medial end of an atlas pia lies about 1 mm inside the brain, so it
    cannot be closed against an edge.
    """
    edge = annotations.edge
    if annotations.atlas_brain is not None:
        return _without_exclusions(_atlas_tissue(annotations), annotations)
    if edge is None and require_tissue_edge:
        raise ValueError(
            "Expected exactly one global tissue-edge annotation; "
            f"found {len(annotations.side_boundaries)}."
        )

    piece_polygons: list[Polygon | MultiPolygon] = []
    for piece in annotations.pieces:
        tissue_piece = BoundaryAnnotations(
            pial=piece.pial,
            wm=None,
            side_boundaries=(),
            exclusions=(),
            ribbon=(piece.ribbon if edge is None and allow_ribbon_fallback else None),
        )
        try:
            polygon, _ = build_cortical_ribbon_polygon(
                tissue_piece,
                edge_line=edge,
            )
        except ValueError as exc:
            raise ValueError(
                f"Tissue piece {piece.tissue_piece_id!r} could not be closed "
                f"against the tissue edge: {exc}"
            ) from exc
        piece_polygons.append(polygon)

    return _without_exclusions(unary_union(piece_polygons), annotations)


def _atlas_tissue(annotations: BoundaryAnnotationSet) -> Polygon | MultiPolygon:
    """Return the area of a closed tissue edge, else the atlas brain outline."""
    assert annotations.atlas_brain is not None
    edge = annotations.edge
    if edge is not None and _is_nearly_closed(edge):
        return Polygon(edge)
    if annotations.side_boundaries:
        LOGGER.warning(
            "The tissue edge is not one closed line; the atlas brain outline is "
            "used as the tissue instead."
        )
    return annotations.atlas_brain


def _is_nearly_closed(edge: LineString) -> bool:
    """Tell whether the ends meet; a line drawn by hand leaves a small gap."""
    gap = Point(edge.coords[0]).distance(Point(edge.coords[-1]))
    return bool(gap <= MAX_CLOSING_SHARE * edge.length)


def _without_exclusions(
    tissue_polygon: Polygon | MultiPolygon, annotations: BoundaryAnnotationSet
) -> Polygon | MultiPolygon:
    """Subtract every exclusion and check what is left."""
    if annotations.exclusions and tissue_polygon.is_valid:
        tissue_polygon = tissue_polygon.difference(
            unary_union(list(annotations.exclusions))
        )
    if (
        tissue_polygon.is_empty
        or not tissue_polygon.is_valid
        or not isinstance(tissue_polygon, Polygon | MultiPolygon)
    ):
        raise ValueError(
            "The tissue annotations did not produce a valid non-empty "
            "Polygon or MultiPolygon after exclusions."
        )
    return tissue_polygon
