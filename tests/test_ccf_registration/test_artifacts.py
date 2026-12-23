"""Folds, damage, debris and foreign tissue get a reason instead of a region."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon, box

from merxen.ccf_registration import stage
from merxen.ccf_registration.artifacts import (
    FlaggedArea,
    find_artifacts,
    find_loose_pieces,
    flag_points,
    flagged_features,
    grow_outside_brain,
    lies_outside_brain,
    polygonal,
)
from merxen.ccf_registration.config import CcfRegistrationConfig
from merxen.ccf_registration.fit import SectionFit
from merxen.ccf_registration.hints import RegistrationHints
from merxen.ccf_registration.section_image import SectionImage
from merxen.ccf_registration.section_map import annotate_points, build_section_map
from merxen.ccf_registration.stage import match_status, register_section
from merxen.ccf_registration.tissue import build_tissue_mask, mark_excluded
from merxen.ccf_registration.warp import WarpGrid

from .conftest import (
    TYPES,
    PhantomReference,
    PhantomSection,
    cut_section,
    phantom_types,
)

IMAGE_UM = 7.0


@pytest.fixture(scope="module")
def cut() -> PhantomSection:
    return cut_section(n=60_000)


@pytest.fixture(scope="module")
def fit(cut: PhantomSection) -> SectionFit:
    """The true plane without a warp."""
    grid = WarpGrid.around((cut.xy_um - cut.pose.origin_um) / 1000.0, control_mm=0.5)
    still = np.zeros((2, *grid.shape), dtype=np.float32)
    return SectionFit(cut.pose, grid, still, still, 1.0)


def _picture(xy_um: np.ndarray, *extra: tuple[Any, float]) -> SectionImage:
    """Draw nuclei on a dim background, plus shapes that shine."""
    lower = xy_um.min(0) - 300
    nx, ny = np.ceil((xy_um.max(0) + 300 - lower) / IMAGE_UM).astype(int)
    index = ((xy_um - lower) / IMAGE_UM).astype(int)
    nuclei = np.zeros((ny, nx))
    np.add.at(nuclei, (index[:, 1], index[:, 0]), 1.0)
    noise = np.random.default_rng(3).normal(0, 4, nuclei.shape)
    values = 100 + noise + 2000 * ndimage.gaussian_filter(nuclei, 1.0)
    ys, xs = np.mgrid[0:ny, 0:nx]
    centres = (np.stack([xs, ys], -1).reshape(-1, 2) + 0.5) * IMAGE_UM + lower
    for shape, light in extra:
        inside = FlaggedArea("debris", shape).contains(centres).reshape(ny, nx)
        values += light * ndimage.gaussian_filter(inside.astype(float), 1.5)
    return SectionImage(values, IMAGE_UM, (float(lower[0]), float(lower[1])))


def _config(**changes: object) -> CcfRegistrationConfig:
    return CcfRegistrationConfig.model_validate(
        {
            "dataset_name": "S1",
            "platform": "XENIUM",
            "latest_zarr_path": "x.zarr",
            "output_dir": "out",
            "reference_dir": "ref",
            "device": "cpu",
            **changes,
        }
    )


def test_an_intact_section_has_no_flagged_area(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    found = find_artifacts(
        cut.xy_um,
        cut.subclass,
        fit,
        phantom.region,
        phantom.region_atlas,
        _picture(cut.xy_um),
    )
    assert found == []
    assert find_loose_pieces(cut.xy_um) == []


def test_a_fibre_is_debris_and_a_broad_haze_is_a_fold(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    fibre = LineString([(6000, 6000), (6900, 6300)]).buffer(40)
    haze = Point(8600, 6800).buffer(300)
    image = _picture(cut.xy_um, (fibre, 4000.0), (haze, 90.0))

    found = find_artifacts(
        cut.xy_um, cut.subclass, fit, phantom.region, phantom.region_atlas, image
    )

    areas = {area.reason: area.shape for area in found}
    assert sorted(area.reason for area in found) == ["debris", "fold"]
    assert areas["debris"].intersection(fibre).area > 0.7 * fibre.area
    assert areas["fold"].intersection(haze).area > 0.7 * haze.area
    assert areas["fold"].area < 1.6 * haze.area


def test_a_layer_full_of_nuclei_is_not_debris(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    """The granule layer is bright because it is packed."""
    band = LineString([(5500, 6000), (8000, 6000)]).buffer(50)
    rng = np.random.default_rng(5)
    packed = rng.uniform((5500, 5950), (8000, 6050), (2500, 2))
    xy_um = np.concatenate([cut.xy_um, packed])
    inside = phantom_types(cut.pose.apply(packed), rng).astype(int)
    names = np.concatenate([cut.subclass, np.array(TYPES)[inside]])

    found = find_artifacts(
        xy_um, names, fit, phantom.region, phantom.region_atlas, _picture(xy_um)
    )

    assert not [area for area in found if area.shape.intersects(band)]


def test_cells_that_fit_nowhere_nearby_are_altered_tissue(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    scar = Point(7000, 6000).buffer(500)
    names = cut.subclass.copy()
    # Cortex types in the middle of the thalamus.
    names[FlaggedArea("fold", scar).contains(cut.xy_um)] = TYPES[0]

    found = find_artifacts(
        cut.xy_um, names, fit, phantom.region, phantom.region_atlas, None
    )

    assert [area.reason for area in found] == ["altered_tissue"]
    assert found[0].shape.intersection(scar).area > 0.8 * scar.area
    assert found[0].shape.area < 1.3 * scar.area


def test_a_slightly_misplaced_region_is_not_altered_tissue(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    """Its cells are normal ones that the fit puts 200 um away."""
    rng = np.random.default_rng(7)
    patch = FlaggedArea("fold", Point(7000, 8500).buffer(900)).contains(cut.xy_um)
    moved = cut.pose.apply(cut.xy_um[patch] + np.array([0.0, -200.0]))
    names = cut.subclass.copy()
    names[patch] = np.array(TYPES)[phantom_types(moved, rng).astype(int)]

    found = find_artifacts(
        cut.xy_um, names, fit, phantom.region, phantom.region_atlas, None
    )

    assert found == []


def test_a_wrong_match_flags_nothing_as_altered(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    names = np.roll(np.array(TYPES), 6)[
        [TYPES.index(str(name)) for name in cut.subclass]
    ]
    found = find_artifacts(
        cut.xy_um, names, fit, phantom.region, phantom.region_atlas, None
    )
    assert found == []


def _with_strip(cut: PhantomSection) -> tuple[np.ndarray, np.ndarray, Polygon]:
    """Put part of another section below this one; it touches at one place."""
    rng = np.random.default_rng(11)
    low = cut.xy_um[:, 1].max()
    middle = cut.xy_um[cut.xy_um[:, 1].argmax(), 0]
    strip = Polygon(
        [
            (middle - 1500, low + 150),
            (middle + 1500, low + 150),
            (middle + 1500, low + 500),
            (middle - 1500, low + 500),
        ]
    )
    cells = rng.uniform(strip.bounds[:2], strip.bounds[2:], (1200, 2))
    bridge = rng.uniform((middle - 30, low - 60), (middle + 30, low + 170), (16, 2))
    xy_um = np.concatenate([cut.xy_um, cells, bridge])
    names = np.concatenate([cut.subclass, rng.choice(TYPES[:4], 1216)])
    return xy_um, names, strip


def test_part_of_a_neighbouring_section_is_extra_tissue(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    xy_um, _, strip = _with_strip(cut)

    (piece,) = find_loose_pieces(xy_um)

    atlas = phantom.region_atlas
    assert piece.reason == "extra_tissue"
    assert lies_outside_brain(piece, xy_um, fit, atlas)
    part = FlaggedArea(
        "extra_tissue", piece.shape.intersection(Point(strip.centroid).buffer(600))
    )
    (grown,) = grow_outside_brain([part], xy_um, fit, atlas)
    assert grown.shape.intersection(strip).area > 0.85 * strip.area
    assert grown.contains(cut.xy_um).sum() <= 0.001 * len(cut.xy_um)
    # Growing a piece that is complete must not creep over the section.
    (again,) = grow_outside_brain([grown], xy_um, fit, atlas)
    assert again.shape.area == pytest.approx(grown.shape.area, rel=0.01)


def test_pieces_that_meet_become_one_area(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    xy_um, _, strip = _with_strip(cut)
    left, low, right, high = strip.bounds
    ends = [
        FlaggedArea("extra_tissue", box(left, low, left + 600, high)),
        FlaggedArea("extra_tissue", box(right - 600, low, right, high)),
    ]
    assert len(grow_outside_brain(ends, xy_um, fit, phantom.region_atlas)) == 1


def test_a_separate_piece_inside_the_atlas_brain_is_kept(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    """A crack around a piece of brain does not make it foreign."""
    distance = np.linalg.norm(cut.xy_um - np.array([7000.0, 6000.0]), axis=1)
    xy_um = cut.xy_um[(distance < 600) | (distance > 800)]
    pieces = find_loose_pieces(xy_um)
    assert len(pieces) == 1
    assert not lies_outside_brain(pieces[0], xy_um, fit, phantom.region_atlas)


def test_register_section_leaves_damage_and_foreign_tissue_out(
    phantom: PhantomReference,
) -> None:
    cut = cut_section(n=60_000)
    xy_um, names, strip = _with_strip(cut)
    scar = Point(7000, 6000).buffer(500)
    names[FlaggedArea("fold", scar).contains(xy_um)] = TYPES[0]
    hints = RegistrationHints(orientation="coronal", position_mm=6.0)

    result = register_section(xy_um, names, phantom, _config(), hints=hints)
    ignored = register_section(
        xy_um, names, phantom, _config(flag_artifacts=False), hints=hints
    )

    assert {area.reason for area in result.flagged} == {
        "altered_tissue",
        "extra_tissue",
    }
    reasons = flag_points(result.flagged, xy_um)
    in_strip = FlaggedArea("fold", strip).contains(xy_um)
    in_scar = FlaggedArea("fold", scar.buffer(-60)).contains(xy_um)
    assert (reasons[in_strip] == "extra_tissue").mean() > 0.9
    assert (reasons[in_scar] == "altered_tissue").mean() > 0.95
    near = in_strip | FlaggedArea("fold", scar.buffer(150)).contains(xy_um)
    assert (reasons[~near] != "").mean() < 0.005
    counted = result.quality["flagged"]
    assert counted["extra_tissue"]["cells"] == (reasons == "extra_tissue").sum()
    assert result.quality["flagged_cell_fraction"] == pytest.approx(
        (reasons != "").mean(), abs=1e-4
    )
    assert ignored.flagged == [] and ignored.quality["flagged"] == {}


def test_keep_in_the_hints_overrules_the_detection() -> None:
    found = [FlaggedArea("fold", Point(0, 0).buffer(100))]
    everything = [(-200, -200), (200, -200), (200, 200), (-200, 200)]
    half = [(0, -200), (200, -200), (200, 200), (0, 200)]
    assert RegistrationHints(keep=[everything]).flagged_areas(found) == []
    (rest,) = RegistrationHints(keep=[half]).flagged_areas(found)
    points = np.array([[-50.0, 0], [50, 0]])
    assert flag_points([rest], points).tolist() == ["fold", ""]


def test_keep_around_a_loose_piece_stops_it_from_growing(
    phantom: PhantomReference,
) -> None:
    cut = cut_section(n=60_000)
    xy_um, names, strip = _with_strip(cut)
    around = list(strip.buffer(20, join_style="mitre").exterior.coords)
    hints = RegistrationHints(orientation="coronal", position_mm=6.0, keep=[around])

    result = register_section(xy_um, names, phantom, _config(), hints=hints)

    assert "extra_tissue" not in result.quality["flagged"]


def test_detected_areas_do_not_overlap() -> None:
    found = [
        FlaggedArea("altered_tissue", Point(0, 0).buffer(100)),
        FlaggedArea("extra_tissue", Point(50, 0).buffer(100)),
    ]
    first, second = RegistrationHints().flagged_areas(found)
    assert (first.reason, second.reason) == ("extra_tissue", "altered_tissue")
    assert first.shape.intersection(second.shape).area == pytest.approx(0, abs=1e-6)


def test_a_hint_polygon_that_crosses_itself_keeps_both_halves() -> None:
    ring = [(0, 0), (1000, 1000), (1000, 0), (0, 1000)]
    (area,) = RegistrationHints(exclude=[ring]).flagged_areas()
    assert area.shape.area == pytest.approx(500_000)


@pytest.mark.parametrize("field", ["exclude", "keep"])
@pytest.mark.parametrize("ring", [[(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)]])
def test_a_hint_polygon_without_an_area_is_refused(
    field: str, ring: list[tuple[float, float]]
) -> None:
    with pytest.raises(ValueError, match="at least 3 points"):
        RegistrationHints.model_validate({field: [ring]})


def test_tissue_cut_off_by_a_flagged_area_is_still_tissue(cut: PhantomSection) -> None:
    """A band across a corner leaves a cap that is small, but not glass."""
    top = cut.xy_um[:, 1].min()
    band = FlaggedArea("fold", box(0, top + 300, 20_000, top + 600))
    out = band.contains(cut.xy_um)
    cap = cut.xy_um[:, 1] < top + 300
    whole = build_tissue_mask(cut.xy_um)
    kept = build_tissue_mask(cut.xy_um[~out])

    _, mask = mark_excluded(kept, whole, cut.xy_um, band.contains)

    def is_tissue(tissue: np.ndarray) -> float:
        lower = np.array(kept.lower_um)
        index = ((cut.xy_um[cap] - lower) / kept.pixel_um).astype(int)
        return float(tissue[index[:, 1], index[:, 0]].mean())

    assert 0 < cap.sum() < 0.03 * len(cap)
    assert is_tissue(kept.tissue) < 0.1
    assert is_tissue(mask.tissue) > 0.95


def test_the_pia_runs_on_over_a_fold(phantom: PhantomReference) -> None:
    """The lines are drawn as if the fold were intact, so depth beside it stays."""
    cut = cut_section(n=60_000)
    edge = cut.xy_um[np.abs(cut.xy_um[:, 1] - 4500) < 200, 0].min()
    fold = [FlaggedArea("fold", box(edge - 100, 4200, edge + 250, 4800))]
    out = fold[0].contains(cut.xy_um)
    assert out.sum() > 20

    def detect(*_args: object) -> list[FlaggedArea]:
        return fold

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage, "find_artifacts", detect)
        result = register_section(
            cut.xy_um,
            cut.subclass,
            phantom,
            _config(),
            hints=RegistrationHints(orientation="coronal", position_mm=6.0),
        )

    assert [area.reason for area in result.flagged] == ["fold"]
    whole = build_tissue_mask(cut.xy_um)
    assert np.array_equal(result.mask.tissue, whole.tissue)
    assert result.mask.scanned.all() == whole.scanned.all()


def test_a_manual_polygon_wins_over_a_detected_reason() -> None:
    areas = [
        FlaggedArea("fold", Point(0, 0).buffer(100)),
        FlaggedArea("manual", Point(0, 0).buffer(50)),
    ]
    points = np.array([[0.0, 0], [80, 0], [200, 0], [np.nan, 0]])
    for order in (areas, areas[::-1]):
        assert flag_points(order, points).tolist() == ["manual", "fold", "", ""]


def test_flagged_cells_keep_their_position_but_get_no_region(
    cut: PhantomSection, fit: SectionFit, phantom: PhantomReference
) -> None:
    atlas = phantom.region_atlas
    section = build_section_map(fit, atlas, build_tissue_mask(cut.xy_um))
    points = cut.xy_um[:400]
    flagged = np.arange(400) < 40

    plain = annotate_points(fit, atlas, section, points)
    frame = annotate_points(fit, atlas, section, points, excluded=flagged)

    assert (frame.loc[flagged, "ccf_structure"] == "excluded").all()
    assert (frame.loc[flagged, "ccf_parcellation_index"] == -1).all()
    assert frame.loc[flagged, "ccf_border_distance_um"].isna().all()
    position = ["ccf_ap_mm", "ccf_dv_mm", "ccf_ml_mm"]
    assert np.array_equal(frame[position], plain[position])
    others = ["ccf_structure", "ccf_division", "ccf_parcellation_index"]
    kept, before = (part.loc[~flagged, others].astype(str) for part in (frame, plain))
    assert (kept == before).all(None)


def test_flagged_features_name_the_reason() -> None:
    (feature,) = flagged_features([FlaggedArea("fold", Point(0, 0).buffer(500))])
    assert feature["properties"]["role"] == "flagged_tissue"
    assert feature["properties"]["reason"] == "fold"
    assert feature["properties"]["area_mm2"] == pytest.approx(0.785, abs=0.01)


def test_polygonal_drops_lines_and_points() -> None:
    square = Point(0, 0).buffer(10)
    assert polygonal(LineString([(0, 0), (1, 1)])) is None
    assert polygonal(square.union(LineString([(50, 0), (60, 0)]))) == square


def test_many_flagged_cells_ask_for_a_review() -> None:
    quality = {
        "plane_score": 1.4,
        "plane_score_gap": 1.2,
        "outline_mismatch": 0.02,
        "min_area_change": 0.8,
        "max_area_change": 1.3,
    }
    assert match_status({**quality, "flagged_cell_fraction": 0.05})[0] == "pass"
    status, reasons = match_status({**quality, "flagged_cell_fraction": 0.2})
    assert status == "review" and "flagged" in reasons[0]


def test_flagged_area_is_immutable() -> None:
    area = FlaggedArea("fold", Point(0, 0).buffer(1))
    with pytest.raises(dataclasses.FrozenInstanceError):
        area.reason = "debris"  # type: ignore[misc]
