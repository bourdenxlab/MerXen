"""Hints file and QuickNII / VisuAlign export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from skimage.io import imread

from merxen.ccf_registration.fit import SectionFit
from merxen.ccf_registration.hints import RegistrationHints
from merxen.ccf_registration.quicknii import quicknii_anchoring, write_visualign
from merxen.ccf_registration.section_image import SectionImage
from merxen.ccf_registration.warp import WarpGrid

from .conftest import PhantomSection


def _unwarped(section: PhantomSection) -> SectionFit:
    grid = WarpGrid.around(np.array([[-7.0, -7.0], [7.0, 7.0]]))
    still = np.zeros((2, *grid.shape), dtype=np.float32)
    return SectionFit(section.pose, grid, still, still, 1.0)


def test_missing_hints_file_setting_gives_empty_hints() -> None:
    hints = RegistrationHints.read(None)

    assert hints.landmarks == []
    assert not hints.excluded(np.zeros((3, 2))).any()


def test_hints_exclude_points_inside_a_polygon(tmp_path: Path) -> None:
    path = tmp_path / "hints.json"
    path.write_text(json.dumps({"exclude": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}))

    excluded = RegistrationHints.read(path).excluded(np.array([[5.0, 5], [15, 5]]))

    assert excluded.tolist() == [True, False]


def test_hints_reject_unknown_fields(tmp_path: Path) -> None:
    path = tmp_path / "hints.json"
    path.write_text('{"orientaton": "coronal"}')

    with pytest.raises(ValidationError):
        RegistrationHints.read(path)


def test_position_window_follows_the_cutting_axis() -> None:
    hints = RegistrationHints(position_mm=1.0, position_tolerance_mm=0.4)

    assert hints.position_window("coronal") == pytest.approx((0.6, 1.4))
    # Sagittal hints count from the midline at ML 5.7 mm.
    assert hints.position_window("sagittal") == pytest.approx((4.3, 5.1))
    assert RegistrationHints().position_window(None) is None


def test_position_window_ends_at_the_midline() -> None:
    hints = RegistrationHints(position_mm=0.1, position_tolerance_mm=0.4)

    assert hints.position_window("sagittal") == pytest.approx((5.2, 5.7))


@pytest.mark.parametrize(
    ("orientation", "position", "meaning"),
    [
        ("sagittal", 7.2, "distance from the midline"),
        ("sagittal", -0.5, "distance from the midline"),
        ("coronal", 14.0, "AP coordinate"),
        (None, 6.0, "needs an orientation"),
    ],
)
def test_position_window_rejects_an_unusable_position(
    orientation: str | None, position: float, meaning: str
) -> None:
    with pytest.raises(ValueError, match=meaning):
        RegistrationHints(position_mm=position).position_window(orientation)


@pytest.mark.parametrize(
    ("hint", "found", "at_limit"),
    [
        (6.0, 6.0, False),
        (6.0, 6.29, True),
        (6.0, 5.701, True),
        (6.0, 6.25, False),
        # A plane on the midline cannot lie further towards it.
        (0.1, 0.0, False),
        (0.3, 0.0, False),
        (None, 6.0, False),
    ],
)
def test_at_position_limit_tells_whether_the_hint_stopped_the_plane(
    hint: float | None, found: float, at_limit: bool
) -> None:
    hints = RegistrationHints(position_mm=hint, position_tolerance_mm=0.3)

    assert hints.at_position_limit(found) == at_limit


def test_quicknii_anchoring_reproduces_the_plane(section: PhantomSection) -> None:
    fit = _unwarped(section)
    anchoring = np.array(quicknii_anchoring(fit, 1000, 800, 14.0)).reshape(3, 3)

    voxel = anchoring[0] + 0.25 * anchoring[1] + 0.5 * anchoring[2]

    ap, dv, ml = fit.pose.apply(np.array([[250 * 14.0, 400 * 14.0]]))[0]
    expected = [ml / 0.025, 528 - ap / 0.025, 320 - dv / 0.025]
    np.testing.assert_allclose(voxel, expected, atol=1e-6)


def test_visualign_export_places_an_image_with_an_offset(
    section: PhantomSection, tmp_path: Path
) -> None:
    fit = _unwarped(section)
    values = np.arange(800 * 1000, dtype=np.float32).reshape(800, 1000)
    image = SectionImage(values, 14.0, (-140.0, 280.0))

    path, picture = write_visualign(fit, image, tmp_path)

    slice_ = json.loads(path.read_text())["slices"][0]
    markers = np.array(slice_["markers"])
    # Without a warp no marker moves.
    np.testing.assert_allclose(markers[:, :2], markers[:, 2:], atol=0.02)
    ap, dv, ml = fit.pose.apply(np.array([[-140.0, 280.0]]))[0] / 0.025
    np.testing.assert_allclose(slice_["anchoring"][:3], [ml, 528 - ap, 320 - dv])
    assert slice_["filename"] == picture.name
    assert imread(picture).shape == (800, 1000)
