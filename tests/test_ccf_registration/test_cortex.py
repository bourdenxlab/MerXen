"""Automatic pial and white-matter lines on an artificial brain."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import shape

from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.cortex import cortical_annotations, cortical_pieces
from merxen.ccf_registration.fit import SectionFit
from merxen.ccf_registration.pose import Pose
from merxen.ccf_registration.section_map import build_section_map
from merxen.ccf_registration.tissue import build_tissue_mask
from merxen.ccf_registration.warp import WarpGrid

from .conftest import PhantomReference, cut_section

Features = list[tuple[str, Any]]


def _true_fit(pose: Pose) -> SectionFit:
    """The plane the section was cut along, without a warp."""
    grid = WarpGrid.around(np.array([[-7.0, -7.0], [7.0, 7.0]]))
    still = np.zeros((2, *grid.shape), dtype=np.float32)
    return SectionFit(pose, grid, still, still, 1.0)


def _lines(phantom: PhantomReference, kept_ml_mm: float) -> tuple[np.ndarray, Features]:
    """Outline the cortex of an upright section scanned up to one ML position."""
    cut = cut_section(rotation=0.0, tilt=0.0)
    xy_um = cut.xy_um[cut.ccf_mm[:, 2] < kept_ml_mm]
    fit = _true_fit(cut.pose)
    mask = build_tissue_mask(xy_um)
    atlas = phantom.region_atlas
    section = build_section_map(fit, atlas, mask)
    pieces = cortical_pieces(fit, atlas, section, mask)
    features = cortical_annotations(pieces, section, atlas, mask)["features"]
    return xy_um, [(f["properties"]["role"], shape(f["geometry"])) for f in features]


@pytest.mark.parametrize("beyond_midline_mm", [0.0, 0.3])
def test_hemisection_cut_at_the_midline_gets_no_pia_in_the_absent_half(
    phantom: PhantomReference, beyond_midline_mm: float
) -> None:
    """The scan ends at the midline; the atlas goes on behind it."""
    xy_um, features = _lines(phantom, CCF_MIDLINE_ML_MM + beyond_midline_mm)
    cells = cKDTree(xy_um)

    lines = [geometry for role, geometry in features if role == "pial_boundary"]
    assert len(lines) == 1
    vertices = np.array(shapely.segmentize(lines[0], 20.0).coords)
    assert cells.query(vertices)[0].max() < 250


def test_scan_cut_through_a_hemisphere_keeps_the_estimated_surface(
    phantom: PhantomReference,
) -> None:
    """Less than 1 mm of the second hemisphere is missing, not all of it."""
    xy_um, features = _lines(phantom, 10.2)
    cells = cKDTree(xy_um)

    lines = [geometry for role, geometry in features if role == "pial_boundary"]
    vertices = np.concatenate([np.array(line.coords) for line in lines])
    assert len(lines) == 2
    assert 300 < cells.query(vertices)[0].max() < 1000


@pytest.mark.parametrize("kept_ml_mm", [CCF_MIDLINE_ML_MM, 10.2, 12.0])
def test_brain_outline_holds_the_cells_and_no_empty_glass(
    phantom: PhantomReference, kept_ml_mm: float
) -> None:
    xy_um, features = _lines(phantom, kept_ml_mm)
    brain = dict(features)["atlas_brain"]

    assert shapely.contains_xy(brain, *xy_um.T).mean() > 0.995
    low, high = xy_um.min(0) - 1500, xy_um.max(0) + 1500
    points = np.random.default_rng(0).uniform(low, high, (20_000, 2))
    points = points[shapely.contains_xy(brain, *points.T)]
    assert np.quantile(cKDTree(xy_um).query(points)[0], 0.999) < 150
