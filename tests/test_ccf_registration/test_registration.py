"""Plane search, warp and their inverses on an artificial brain."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from merxen.ccf_registration.bundle import load_fit, save_fit
from merxen.ccf_registration.config import CcfRegistrationConfig
from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.fit import ccf_to_section, section_to_ccf
from merxen.ccf_registration.hints import RegistrationHints
from merxen.ccf_registration.image_term import NisslVolume
from merxen.ccf_registration.outline import OutlineTerm
from merxen.ccf_registration.pose import SectionCells, area_centroid, search_pose
from merxen.ccf_registration.stage import (
    Registration,
    match_status,
    register_section,
)
from merxen.ccf_registration.tissue import build_tissue_mask, mark_excluded
from merxen.ccf_registration.warp import (
    WarpGrid,
    dense_velocity,
    exponentiate,
    jacobian_determinant,
    sample_field,
)

from .conftest import TYPES, PhantomReference, PhantomSection, cut_section

GOOD = {
    "plane_score": 1.4,
    "plane_score_gap": 1.2,
    "outline_mismatch": 0.02,
    "min_area_change": 0.8,
    "max_area_change": 1.3,
}


def _config(**changes: object) -> CcfRegistrationConfig:
    values = {
        "dataset_name": "S1",
        "platform": "XENIUM",
        "latest_zarr_path": "x.zarr",
        "output_dir": "out",
        "reference_dir": "ref",
        "device": "cpu",
    }
    return CcfRegistrationConfig.model_validate({**values, **changes})


def _error_mm(found: np.ndarray, truth: np.ndarray) -> float:
    """Median distance; the side of the brain cannot be known."""
    mirrored = truth * [1, 1, -1] + [0, 0, 2 * CCF_MIDLINE_ML_MM]
    return min(
        float(np.median(np.linalg.norm(found - target, axis=1)))
        for target in (truth, mirrored)
    )


@pytest.fixture(scope="module")
def coronal_fit(phantom: PhantomReference) -> tuple[PhantomSection, Registration]:
    cut = cut_section()
    hints = RegistrationHints(orientation="coronal", position_mm=6.3)
    result = register_section(cut.xy_um, cut.subclass, phantom, _config(), hints=hints)
    return cut, result


def test_register_section_recovers_a_tilted_coronal_plane(
    coronal_fit: tuple[PhantomSection, Registration],
) -> None:
    cut, result = coronal_fit

    assert result.fit.pose.orientation == "coronal"
    assert _error_mm(section_to_ccf(result.fit, cut.xy_um), cut.ccf_mm) < 0.25
    assert result.quality["outline_mismatch"] < 0.05
    assert not result.quality["image_used"]


def test_section_and_ccf_mappings_are_inverse(
    coronal_fit: tuple[PhantomSection, Registration],
) -> None:
    cut, result = coronal_fit
    points = section_to_ccf(result.fit, cut.xy_um)

    back, off_plane = ccf_to_section(result.fit, points)

    assert np.percentile(np.linalg.norm(back - cut.xy_um, axis=1), 99) < 5.0
    np.testing.assert_allclose(off_plane, 0, atol=1e-6)


def test_saved_fit_maps_points_identically(
    coronal_fit: tuple[PhantomSection, Registration], out: Path
) -> None:
    cut, result = coronal_fit
    save_fit(result.fit, out, {"note": "x"})

    loaded, _ = load_fit(out)

    np.testing.assert_allclose(
        section_to_ccf(loaded, cut.xy_um[:500]),
        section_to_ccf(result.fit, cut.xy_um[:500]),
        atol=1e-5,
    )


def test_search_pose_finds_a_sagittal_section_seen_from_behind(
    phantom: PhantomReference,
) -> None:
    cut = cut_section("sagittal_mirrored", centre=(6.6, 4.0, 4.2), tilt=0.03)
    codes = np.array([TYPES.index(name) for name in cut.subclass])
    origin = area_centroid(cut.xy_um)
    cells = SectionCells((cut.xy_um - origin) / 1000, codes, origin)

    poses = search_pose(phantom.pyramid, cells, window_mm=(3.7, 4.7), seed=0)

    assert poses[0].orientation.startswith("sagittal")
    found = poses[0].apply(cut.xy_um)
    off = np.abs(
        np.median(np.abs(found - [0, 0, CCF_MIDLINE_ML_MM]), axis=0)
        - np.median(np.abs(cut.ccf_mm - [0, 0, CCF_MIDLINE_ML_MM]), axis=0)
    )
    # The regions of the artificial brain barely change from side to side, so
    # the lateral position is less certain than the in-plane one.
    assert np.linalg.norm(found[:, :2] - cut.ccf_mm[:, :2], axis=1).mean() < 0.2
    assert off[2] < 0.5


def test_search_pose_stays_in_the_wanted_range(
    phantom: PhantomReference, section: PhantomSection
) -> None:
    codes = np.array([TYPES.index(name) for name in section.subclass])
    origin = area_centroid(section.xy_um)
    cells = SectionCells((section.xy_um - origin) / 1000, codes, origin)

    # The cells come from AP 6 mm; a hint that says otherwise is obeyed.
    poses = search_pose(
        phantom.pyramid, cells, orientations=("coronal",), window_mm=(7.5, 8.5)
    )

    assert all(7.45 < pose.params[0] < 8.55 for pose in poses)


@pytest.mark.parametrize(
    ("orientation", "centre", "hint", "tolerance"),
    [
        # The cells come from AP 6 mm, and from 1.5 mm off the midline.
        ("coronal", (6.0, 4.0, CCF_MIDLINE_ML_MM), 4.5, 0.3),
        ("sagittal", (6.6, 4.0, CCF_MIDLINE_ML_MM - 1.5), 2.5, 0.2),
    ],
)
def test_final_plane_stays_in_the_hinted_range_and_asks_for_review(
    phantom: PhantomReference,
    orientation: str,
    centre: tuple[float, float, float],
    hint: float,
    tolerance: float,
) -> None:
    cut = cut_section(orientation, centre=centre, tilt=0.02)
    hints = RegistrationHints.model_validate(
        {
            "orientation": orientation,
            "position_mm": hint,
            "position_tolerance_mm": tolerance,
        }
    )

    result = register_section(cut.xy_um, cut.subclass, phantom, _config(), hints=hints)

    ap, _, ml = result.fit.pose.params[:3]
    position = ap if orientation == "coronal" else abs(ml - CCF_MIDLINE_ML_MM)
    assert abs(position - hint) <= tolerance + 1e-4
    assert result.quality["plane_position_mm"] == pytest.approx(position, abs=1e-3)
    assert result.quality["position_at_hint_limit"]
    assert result.quality["status"] != "pass"
    assert any("position hint" in reason for reason in result.quality["reasons"])


def test_sagittal_plane_near_the_midline_is_found_once(
    phantom: PhantomReference,
) -> None:
    cut = cut_section("sagittal", centre=(6.6, 4.0, 5.4), tilt=0.03)
    codes = np.array([TYPES.index(name) for name in cut.subclass])
    origin = area_centroid(cut.xy_um)
    cells = SectionCells((cut.xy_um - origin) / 1000, codes, origin)

    poses = search_pose(
        phantom.pyramid, cells, orientations=("sagittal",), window_mm=(5.1, 5.7)
    )

    # A plane and its mirror image score the same; only one may be reported.
    assert all(pose.params[2] <= CCF_MIDLINE_ML_MM for pose in poses)
    sides = [
        np.concatenate([[pose.score], pose.apply(cut.xy_um[:200]).ravel()])
        for pose in poses
        if pose.orientation == poses[0].orientation
    ]
    for other in sides[1:]:
        assert np.abs(other - sides[0]).max() > 0.1


def test_search_pose_names_the_hint_when_the_range_holds_no_tissue(
    phantom: PhantomReference, section: PhantomSection
) -> None:
    codes = np.array([TYPES.index(name) for name in section.subclass])
    cells = SectionCells((section.xy_um - 7000) / 1000, codes, np.full(2, 7000.0))

    with pytest.raises(ValueError, match="position_mm"):
        search_pose(
            phantom.pyramid, cells, orientations=("coronal",), window_mm=(0.0, 0.1)
        )


@pytest.mark.parametrize(
    ("orientation", "position"), [("sagittal", 7.2), ("coronal", 14.0)]
)
def test_register_section_explains_a_position_outside_the_brain(
    phantom: PhantomReference,
    section: PhantomSection,
    orientation: str,
    position: float,
) -> None:
    hints = RegistrationHints.model_validate(
        {"orientation": orientation, "position_mm": position}
    )

    with pytest.raises(ValueError, match=r"position_mm .* outside the brain"):
        register_section(
            section.xy_um, section.subclass, phantom, _config(), hints=hints
        )


def test_outline_fits_a_section_on_the_midline(phantom: PhantomReference) -> None:
    cut = cut_section("sagittal", centre=(6.6, 4.0, CCF_MIDLINE_ML_MM), tilt=0.0)
    brain, voxel_mm = phantom.brain("cpu")
    term = OutlineTerm.build(build_tissue_mask(cut.xy_um), cut.pose, brain, voxel_mm)
    grid = WarpGrid.around(np.array([[-7.0, -7.0], [7.0, 7.0]]))
    params = torch.as_tensor(cut.pose.params[None], dtype=torch.float32)

    on_midline = term.mismatch(params, torch.zeros(2, *grid.shape), grid)
    params[0, 2] -= 0.1
    beside = term.mismatch(params, torch.zeros(2, *grid.shape), grid)

    # The brain does not get thinner within the last 0.1 mm.
    assert float(on_midline) == pytest.approx(float(beside), abs=0.005)


def test_nissl_volume_is_continuous_across_the_midline() -> None:
    volume = NisslVolume(torch.ones(4, 4, 4), 0.1)
    lateral = torch.tensor([-0.06, -0.02, 0.0, 0.02, 0.06, 0.5])
    points = torch.stack(
        [
            torch.full((6,), 0.2),
            torch.full((6,), 0.2),
            CCF_MIDLINE_ML_MM + lateral,
        ],
        -1,
    )

    sampled = volume.sample(points)

    np.testing.assert_allclose(sampled.numpy(), [1, 1, 1, 1, 1, 0], atol=1e-4)


def _side_polygon(section: PhantomSection, width_um: float) -> tuple[list, float]:
    """Return a polygon over the left side that reaches far over empty glass."""
    edge = float(section.xy_um[:, 0].min()) + width_um
    low, high = section.xy_um[:, 1].min() - 900, section.xy_um[:, 1].max() + 900
    ring = [(edge - 9000, low), (edge, low), (edge, high), (edge - 9000, high)]
    return [[(float(x), float(y)) for x, y in ring]], edge


def test_cells_without_any_position_are_not_blamed_on_the_hints(
    phantom: PhantomReference,
) -> None:
    with pytest.raises(ValueError, match="No cell has a position"):
        register_section(
            np.full((50, 2), np.nan), np.full(50, TYPES[0]), phantom, _config()
        )


def test_hints_that_exclude_every_cell_are_named(
    phantom: PhantomReference,
) -> None:
    everything = [(-1e7, -1e7), (1e7, -1e7), (1e7, 1e7), (-1e7, 1e7)]
    with pytest.raises(ValueError, match="exclude polygons in the hints"):
        register_section(
            np.random.default_rng(0).uniform(0, 1000, (50, 2)),
            np.full(50, TYPES[0]),
            phantom,
            _config(),
            hints=RegistrationHints(exclude=[everything]),
        )


def test_excluded_tissue_is_unknown_and_not_empty_glass(
    section: PhantomSection,
) -> None:
    polygon, edge = _side_polygon(section, 900)
    hints = RegistrationHints(exclude=polygon)
    kept = build_tissue_mask(section.xy_um[~hints.excluded(section.xy_um)])
    whole = build_tissue_mask(section.xy_um)

    scan, mask = mark_excluded(kept, whole, section.xy_um, hints.excluded)

    centres = mask.centres_um()
    pose = section.pose
    radius = pose.apply(centres.reshape(-1, 2)) - [6.6, 4.0, CCF_MIDLINE_ML_MM]
    radius = np.linalg.norm(radius / [6.0, 3.4, 5.2], axis=1).reshape(mask.tissue.shape)
    beyond = centres[..., 0] < edge - 100
    # Gaps between cells are covered as well, but no glass outside the brain.
    assert not mask.scanned[beyond & (radius < 0.98)].any()
    assert mask.scanned[beyond & (radius > 1.04)].all()
    assert mask.scanned[centres[..., 0] > edge + 25].all()
    np.testing.assert_array_equal(mask.tissue, kept.tissue)
    # The straight polygon border is not a cut by the scan area.
    assert kept.cut_fraction() > 0.05
    assert scan.cut_fraction() == 0
    assert scan.scanned.all()


def test_scan_cut_survives_an_exclusion_elsewhere() -> None:
    section = cut_section(n=60_000)
    # The scan area ends inside the tissue on the right.
    limit = np.quantile(section.xy_um[:, 0], 0.8)
    xy_um = section.xy_um[section.xy_um[:, 0] < limit]
    polygon, _ = _side_polygon(section, 900)
    hints = RegistrationHints(exclude=polygon)
    whole = build_tissue_mask(xy_um)
    kept = build_tissue_mask(xy_um[~hints.excluded(xy_um)])

    scan, _ = mark_excluded(kept, whole, xy_um, hints.excluded)

    assert scan.cut_fraction() == pytest.approx(whole.cut_fraction(), rel=0.2)


def test_exclusion_at_the_tissue_edge_does_not_pull_the_fit(
    phantom: PhantomReference, section: PhantomSection
) -> None:
    polygon, _ = _side_polygon(section, 900)
    base = {"orientation": "coronal", "position_mm": 6.0}

    plain, excluded = (
        register_section(
            section.xy_um,
            section.subclass,
            phantom,
            _config(),
            hints=RegistrationHints.model_validate(values),
        )
        for values in (base, {**base, "exclude": polygon})
    )

    mismatch = plain.quality["outline_mismatch"]
    assert excluded.quality["outline_mismatch"] == pytest.approx(mismatch, abs=0.01)
    assert excluded.quality["scan_cut_fraction"] == pytest.approx(
        plain.quality["scan_cut_fraction"], abs=0.01
    )


def test_landmarks_pull_the_fit_and_report_their_error(
    phantom: PhantomReference, section: PhantomSection
) -> None:
    marks = [
        {"xy_um": tuple(section.xy_um[i]), "ccf_mm": tuple(section.ccf_mm[i])}
        for i in (0, 500, 900, 1300)
    ]
    hints = RegistrationHints.model_validate(
        {"orientation": "coronal", "position_mm": 6.0, "landmarks": marks}
    )

    result = register_section(
        section.xy_um, section.subclass, phantom, _config(), hints=hints
    )

    assert len(result.quality["landmark_error_um"]) == 4
    assert np.median(result.quality["landmark_error_um"]) < 200


def test_register_section_needs_known_cell_types(
    phantom: PhantomReference, section: PhantomSection
) -> None:
    unknown = np.full(len(section.xy_um), "unlabelled")
    with pytest.raises(ValueError, match="known WMB subclass"):
        register_section(section.xy_um, unknown, phantom, _config())


def test_position_hint_requires_an_orientation(
    phantom: PhantomReference, section: PhantomSection
) -> None:
    with pytest.raises(ValueError, match="needs an orientation"):
        register_section(
            section.xy_um,
            section.subclass,
            phantom,
            _config(),
            hints=RegistrationHints(position_mm=6.0),
        )


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({}, "pass"),
        ({"plane_score": 0.1}, "fail"),
        ({"plane_score": 0.4}, "review"),
        ({"plane_score_gap": 0.1}, "review"),
        ({"plane_score_gap": None}, "pass"),
        ({"outline_mismatch": 0.3}, "review"),
        ({"min_area_change": 0.1}, "review"),
        ({"position_at_hint_limit": True, "plane_position_mm": 6.3}, "review"),
        ({"position_at_hint_limit": False, "plane_position_mm": 6.0}, "pass"),
    ],
)
def test_match_status_grades_the_quality_values(change: dict, status: str) -> None:
    found, reasons = match_status({**GOOD, **change})

    assert found == status
    assert bool(reasons) == (status != "pass")


def test_warp_is_invertible_and_does_not_fold() -> None:
    grid = WarpGrid.around(np.array([[-3.0, -2.0], [3.0, 2.0]]))
    generator = torch.Generator().manual_seed(0)
    control = 0.3 * torch.randn(2, *grid.control_shape, generator=generator)
    velocity = dense_velocity(control, grid)
    forward, inverse = exponentiate(velocity, grid), exponentiate(-velocity, grid)
    points = torch.rand(500, 2, generator=generator) * 2 - 1

    moved = points + sample_field(forward, grid, points)
    back = moved + sample_field(inverse, grid, moved)

    assert (moved - points).norm(dim=1).max() > 0.05
    # Both fields are interpolated on 0.1 mm nodes, so the inverse is not exact
    # where this deliberately strong warp compresses the area up to six times.
    # Measured worst error in this field: 0.0116 mm on a 1 um grid of points;
    # one in ten random draws of 500 points exceeds 0.01 mm.
    torch.testing.assert_close(back, points, atol=0.015, rtol=0)
    assert jacobian_determinant(forward, grid).min() > 0
