"""Cells in a fold or damage get no depth; the cortex around it is unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from merxen.cortical_depth.boundaries import load_boundary_annotations
from merxen.cortical_depth.pipeline import run_cortical_depth

from .test_frames import (
    PIA_Y_UM,
    _config,
    _read_outputs,
    _write_boundaries,
    _write_store,
)


def _add_flagged(path: Path, corners: list[tuple[float, float]]) -> None:
    lines = json.loads(path.read_text())
    lines["features"].append(
        {
            "type": "Feature",
            "properties": {"role": "flagged_tissue", "reason": "fold"},
            "geometry": {"type": "Polygon", "coordinates": [[*corners, corners[0]]]},
        }
    )
    path.write_text(json.dumps(lines))


@pytest.fixture
def depths(tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Cells without and with a fold at the pia, and which lie in the fold."""
    store = _write_store(tmp_path, platform="XENIUM", attrs={}, with_aligned=False)
    lines = _write_boundaries(tmp_path / "lines.geojson", mirrored=False)
    tables = []
    for name in ("plain", "flagged"):
        folder = tmp_path / name
        run_cortical_depth(_config(folder, lines, zarr_path=store, platform="XENIUM"))
        tables.append(_read_outputs(folder)[0])
        _add_flagged(
            lines,
            [(250, PIA_Y_UM - 50), (650, PIA_Y_UM - 50), (650, 250), (250, 250)],
        )
    x, y = tables[0]["x"], tables[0]["y"]
    inside = x.between(250, 650) & y.between(PIA_Y_UM - 50, 250)
    assert 0 < inside.sum() < len(inside)
    return tables[0], tables[1], inside


def test_flagged_cells_have_no_depth(
    depths: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    _, flagged, inside = depths
    cells = flagged[inside]
    for column in ("laplace_depth", "equivolumetric_depth", "distance_to_pia_um"):
        assert cells[column].isna().all()
    assert not cells["inside_cortical_ribbon"].any()
    assert (cells["cortical_depth_annotation"] == "excluded").all()
    assert (cells["cortical_depth_qc_flag"] == "flagged_tissue").all()


def test_the_depth_around_a_flagged_area_does_not_change(
    depths: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    plain, flagged, inside = depths
    assert plain.loc[~inside, "laplace_depth"].notna().any()
    pd.testing.assert_frame_equal(plain[~inside], flagged[~inside])


def test_flagged_tissue_is_not_cut_out_of_the_ribbon(tmp_path: Path) -> None:
    lines = _write_boundaries(tmp_path / "lines.geojson", mirrored=False)
    _add_flagged(lines, [(300, 0), (600, 0), (600, 250), (300, 250)])
    annotations = load_boundary_annotations(annotation_path=lines)
    assert annotations.exclusions == ()
    assert annotations.flagged_tissue is not None
    assert annotations.flagged_tissue.area == 300 * 250
