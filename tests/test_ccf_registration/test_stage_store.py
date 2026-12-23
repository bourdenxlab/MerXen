"""The whole stage on a small SpatialData store."""

from __future__ import annotations

import dataclasses
import json
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import spatialdata as sd
from click.testing import CliRunner
from shapely.geometry import Point
from spatialdata.models import PointsModel, ShapesModel, TableModel

from merxen.ccf_registration import stage, store_io
from merxen.ccf_registration.config import CcfRegistrationConfig
from merxen.ccf_registration.reference import CcfReference
from merxen.ccf_registration.section_map import annotate_points, build_section_map
from merxen.ccf_registration.stage import (
    Registration,
    choose_label_table,
    run_ccf_registration,
)
from merxen.ccf_registration.store_io import (
    STORE_FOLDER,
    copied_ccf_columns,
    points_with_ccf_columns,
    read_table_obs,
    replace_store_parts,
)
from merxen.ccf_registration.tissue import TissueMask
from merxen.cli import main
from merxen.cortical_depth.boundaries import load_boundary_annotations
from merxen.io.spatialdata_io import spatialdata_write_lock, store_swap_dir

from .conftest import PhantomReference, cut_section

LABELLED = "table_MOSAIK_proseg_clustering_squidpy"
SOURCE = "table_MOSAIK_proseg"
N_CELLS = 12_000
ALIGNED = "_aligned_nonrigid"
SHIFT_UM = np.array([1500.0, -800.0])
POSITION = ["ccf_ap_mm", "ccf_dv_mm", "ccf_ml_mm"]


@pytest.fixture(scope="module")
def pristine_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = cut_section(n=N_CELLS, tilt=0.02, rotation=0.1)
    ids = np.arange(len(cut.xy_um))
    outlines = gpd.GeoDataFrame(
        {"cell_id": ids}, geometry=[Point(xy).buffer(5) for xy in cut.xy_um]
    )
    tables = {}
    for name, positions in ((LABELLED, True), (SOURCE, False)):
        obs = pd.DataFrame(
            {"cell_id": ids, "region": pd.Categorical(["cells"] * len(ids))},
            index=ids.astype(str),
        )
        table = ad.AnnData(X=np.ones((len(ids), 3), dtype=np.float32), obs=obs)
        if positions:
            table.obsm["spatial"] = cut.xy_um
            table.obs["ct_subclass_name"] = pd.Categorical(cut.subclass)
        tables[name] = TableModel.parse(
            table, region="cells", region_key="region", instance_key="cell_id"
        )
    spots = pd.DataFrame(
        {"x": cut.xy_um[:, 0], "y": cut.xy_um[:, 1], "gene": ["Actb"] * len(ids)}
    )
    store = tmp_path_factory.mktemp("ccf") / "latest_spatialdata.zarr"
    sd.SpatialData(
        points={"transcripts": PointsModel.parse(spots)},
        shapes={"cells": ShapesModel.parse(outlines)},
        tables=tables,
    ).write(store)
    return store


@pytest.fixture
def store(pristine_store: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(pristine_store, tmp_path / pristine_store.name))


@pytest.fixture
def config(
    store: Path, out: Path, phantom: PhantomReference, monkeypatch: pytest.MonkeyPatch
) -> CcfRegistrationConfig:
    monkeypatch.setattr(CcfReference, "open", lambda _directory: phantom)
    hints = out.parent / "hints.json"
    hints.write_text(json.dumps({"orientation": "coronal", "position_mm": 6.1}))
    return CcfRegistrationConfig(
        dataset_name="S1",
        platform="XENIUM",
        latest_zarr_path=store,
        output_dir=out,
        reference_dir=out,
        hints_path=hints,
        device="cpu",
    )


def test_stage_adds_columns_and_keeps_everything_else(
    config: CcfRegistrationConfig, store: Path, pristine_store: Path
) -> None:
    paths = run_ccf_registration(config)

    before, after = sd.read_zarr(pristine_store), sd.read_zarr(store)
    for name in (LABELLED, SOURCE):
        old, new = before.tables[name].obs, after.tables[name].obs
        pd.testing.assert_frame_equal(new[list(old.columns)], old)
        added = [column for column in new if column not in old]
        assert len(added) == 14
        assert all(column.startswith("ccf_") for column in added)
        assert np.isfinite(new[["ccf_ap_mm", "ccf_dv_mm", "ccf_ml_mm"]]).all(None)
        assert (new["ccf_division"] == "Isocortex").any()
    old, new = (item.points["transcripts"].compute() for item in (before, after))
    pd.testing.assert_frame_equal(new[list(old.columns)], old)
    assert set(new) - set(old) == {
        "ccf_ap_mm",
        "ccf_dv_mm",
        "ccf_ml_mm",
        "ccf_parcellation_index",
    }
    # Transcript and cell at the same place get the same coordinate.
    np.testing.assert_allclose(
        new["ccf_ap_mm"], after.tables[LABELLED].obs["ccf_ap_mm"], atol=1e-3
    )
    kept = {path.name for path in (store / STORE_FOLDER).iterdir()}
    assert kept == {path.name for path in paths.values()}


def test_stage_writes_lines_the_depth_stage_accepts(
    config: CcfRegistrationConfig,
) -> None:
    paths = run_ccf_registration(config)

    pieces = json.loads(paths["cortical_annotation"].read_text())["features"]
    roles = {item["properties"]["role"] for item in pieces}
    assert {"pial_boundary", "gray_white_boundary", "cortical_ribbon"} <= roles
    boundaries = load_boundary_annotations(annotation_path=paths["cortical_annotation"])
    assert boundaries is not None
    levels = json.loads(paths["regions_division"].read_text())["features"]
    assert "Isocortex" in {item["properties"]["acronym"] for item in levels}


def test_stage_can_be_repeated(config: CcfRegistrationConfig, store: Path) -> None:
    run_ccf_registration(config)
    first = sd.read_zarr(store).tables[SOURCE].obs.copy()
    run_ccf_registration(config)

    second = sd.read_zarr(store)
    pd.testing.assert_frame_equal(second.tables[SOURCE].obs, first)
    assert len(second.points["transcripts"].columns) == 7


def test_positions_fall_back_to_outline_centroids(store: Path) -> None:
    _, stored = read_table_obs(store, LABELLED)
    _, derived = read_table_obs(store, SOURCE)

    assert stored is not None and derived is not None
    np.testing.assert_allclose(derived, stored, atol=0.05)


def test_outlines_are_matched_when_one_side_stores_ids_as_text(store: Path) -> None:
    _, expected = read_table_obs(store, SOURCE)
    outlines = sd.read_zarr(store).shapes["cells"]
    outlines.index = outlines.index.astype(str)
    _add(store, "shapes", cells=ShapesModel.parse(outlines))

    _, derived = read_table_obs(store, SOURCE)

    assert expected is not None and derived is not None
    np.testing.assert_array_equal(derived, expected)


def test_failed_write_leaves_the_store_as_it_was(
    store: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    obs, _ = read_table_obs(store, SOURCE)
    extra = tmp_path / "extra.json"
    extra.write_text("{}")
    calls = []
    consolidate = store_io.zarr.consolidate_metadata

    def fail_once(path: Path) -> object:
        calls.append(path)
        if len(calls) == 1:
            raise OSError("disk full")
        return consolidate(path)

    monkeypatch.setattr(store_io.zarr, "consolidate_metadata", fail_once)
    with pytest.raises(OSError, match="disk full"):
        replace_store_parts(store, {SOURCE: obs.assign(ccf_new=1.0)}, files=[extra])

    restored, _ = read_table_obs(store, SOURCE)
    pd.testing.assert_frame_equal(restored, obs)
    assert not (store / STORE_FOLDER).exists()
    assert not store_swap_dir(store).exists()


def test_cli_runs_the_stage(config: CcfRegistrationConfig, tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(config.model_dump_json())

    result = CliRunner().invoke(main, ["register-ccf", "--config", str(path)])

    assert result.exit_code == 0, result.output
    assert "CCF registration complete" in result.output


_FITS: list[Registration] = []


@pytest.fixture
def one_fit(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Reuse one fit for tests of the writing; returns a setter of its status."""
    fit_section = stage.register_section
    status = ["pass"]

    def reuse(*args: Any, **options: Any) -> Registration:
        if not _FITS:
            # The fit is shared, so it must not take the exclusions of one test.
            hints = options["hints"].model_copy(update={"exclude": []})
            _FITS.append(fit_section(*args, **{**options, "hints": hints}))
        quality = {**_FITS[0].quality, "status": status[0]}
        flagged = options["hints"].flagged_areas()
        return dataclasses.replace(_FITS[0], quality=quality, flagged=flagged)

    monkeypatch.setattr(stage, "register_section", reuse)
    return lambda value: status.__setitem__(0, value)


def _aligned_table(
    sdata: sd.SpatialData, source: str, rows: np.ndarray, **columns: object
) -> ad.AnnData:
    """Copy a table the way the pair alignment does: moved, other region."""
    table = sdata.tables[source][rows].copy()
    outlines = sdata.shapes["cells"].geometry.centroid
    native = np.column_stack([outlines.x, outlines.y])[table.obs["cell_id"]]
    table.obsm["spatial"] = native + SHIFT_UM
    table.obs = table.obs.assign(**columns)
    table.obs["region"] = pd.Categorical(["cells" + ALIGNED] * len(rows))
    del table.uns["spatialdata_attrs"]
    return TableModel.parse(
        table, region="cells" + ALIGNED, region_key="region", instance_key="cell_id"
    )


def _add(store: Path, kind: str, **elements: object) -> None:
    sdata = sd.read_zarr(store)
    for key, element in elements.items():
        if key in sdata:
            del sdata[key]
            sdata.delete_element_from_disk(key)
        getattr(sdata, kind)[key] = element
        sdata.write_element(key)


def test_an_aligned_pair_gets_native_coordinates_everywhere(
    config: CcfRegistrationConfig, store: Path
) -> None:
    """The clustered table of an aligned section holds aligned positions."""
    sdata = sd.read_zarr(store)
    moved = sdata.shapes["cells"].copy()
    moved["geometry"] = moved.geometry.translate(*SHIFT_UM)
    n_cells = len(moved)
    order = np.random.default_rng(0).permutation(n_cells)[: n_cells // 2]
    tables = {
        LABELLED: _aligned_table(sdata, LABELLED, np.arange(n_cells)),
        SOURCE + ALIGNED: _aligned_table(sdata, SOURCE, order),
    }
    _add(store, "shapes", **{"cells" + ALIGNED: ShapesModel.parse(moved)})
    _add(store, "tables", **tables)
    before = read_table_obs(store, SOURCE + ALIGNED)[0]

    run_ccf_registration(config)

    after = sd.read_zarr(store)
    native = after.tables[SOURCE].obs
    transcripts = after.points["transcripts"].compute()
    # Cell i and transcript i are at the same native place.
    for obs in (native, after.tables[LABELLED].obs):
        np.testing.assert_allclose(obs[POSITION], transcripts[POSITION], atol=2e-3)
    copy = after.tables[SOURCE + ALIGNED].obs
    pd.testing.assert_frame_equal(copy[list(before.columns)], before)
    added = [column for column in native if column.startswith("ccf_")]
    pd.testing.assert_frame_equal(
        copy[added].reset_index(drop=True),
        native[added].iloc[order].reset_index(drop=True),
    )


def test_an_aligned_table_never_provides_the_labels(store: Path) -> None:
    sdata = sd.read_zarr(store)
    key = LABELLED + ALIGNED
    _add(store, "tables", **{key: _aligned_table(sdata, LABELLED, np.arange(50))})

    assert choose_label_table(store, [key], "ct_subclass_name") == LABELLED
    shutil.rmtree(store / "tables" / LABELLED)
    with pytest.raises(ValueError, match="No table with cell types"):
        choose_label_table(store, [key], "ct_subclass_name")


def test_aligned_table_without_its_native_cells_loses_old_columns(
    config: CcfRegistrationConfig, store: Path, one_fit: Callable[[str], None]
) -> None:
    sdata = sd.read_zarr(store)
    rows = np.arange(40)
    old = {"ccf_ap_mm": 9.0, "ccf_division": "TH"}
    unknown = _aligned_table(sdata, SOURCE, rows, **old)
    # Five cells exist in the native table, the others do not.
    unknown.obs["cell_id"] = rows + len(sdata.shapes["cells"]) - 5
    keys = (SOURCE + ALIGNED, "table_gone" + ALIGNED)
    orphan = _aligned_table(sdata, SOURCE, rows, **old)
    _add(store, "tables", **dict(zip(keys, (unknown, orphan), strict=True)))

    run_ccf_registration(config)

    for key in keys:
        obs = read_table_obs(store, key)[0]
        assert list(obs) == ["cell_id", "region"]
        assert len(obs) == 40


def test_columns_are_copied_by_the_original_id_of_renumbered_cells(
    store: Path,
) -> None:
    sdata = sd.read_zarr(store)
    copy = _aligned_table(sdata, SOURCE, np.array([4, 0, 2]))
    copy.obs["source_cell_id"] = copy.obs["cell_id"].astype(str)
    # Ids from 0 are shifted by one; id 1 would be another cell's.
    copy.obs["instance_id"] = copy.obs["cell_id"].to_numpy() + 1
    copy.uns["spatialdata_attrs"]["instance_key"] = "instance_id"
    _add(store, "tables", **{SOURCE + ALIGNED: copy})
    native = read_table_obs(store, SOURCE)[0]
    native["ccf_ap_mm"] = np.arange(len(native), dtype=np.float32)

    copied = copied_ccf_columns(store, SOURCE, native, SOURCE + ALIGNED, copy.obs)

    assert copied is not None
    assert copied["ccf_ap_mm"].tolist() == [4.0, 0.0, 2.0]
    copy.obs["source_cell_id"] = ["4", "0", "missing"]
    assert copied_ccf_columns(store, SOURCE, native, SOURCE + ALIGNED, copy.obs) is None


def test_no_transcripts_keep_columns_of_an_earlier_run(
    config: CcfRegistrationConfig, store: Path, one_fit: Callable[[str], None]
) -> None:
    before = sd.read_zarr(store).points["transcripts"].compute()
    run_ccf_registration(config)
    annotated = sd.read_zarr(store).points["transcripts"]
    assert set(POSITION) <= set(annotated.columns)
    # The pair alignment copies every column to its own points element.
    copy = PointsModel.parse(annotated.compute().reset_index(drop=True))
    _add(store, "points", **{"transcripts" + ALIGNED: copy})

    run_ccf_registration(config)

    assert points_with_ccf_columns(store) == ["transcripts"]
    aligned = sd.read_zarr(store).points["transcripts" + ALIGNED].compute()
    pd.testing.assert_frame_equal(aligned[list(before.columns)], before)
    assert len(aligned.columns) == len(before.columns)

    run_ccf_registration(config.model_copy(update={"annotate_transcripts": False}))

    assert points_with_ccf_columns(store) == []
    pd.testing.assert_frame_equal(
        sd.read_zarr(store).points["transcripts"].compute(), before
    )


def test_aligned_transcripts_are_refused(config: CcfRegistrationConfig) -> None:
    aligned = config.model_copy(update={"points_key": "transcripts" + ALIGNED})
    with pytest.raises(ValueError, match="frame of the paired section"):
        run_ccf_registration(aligned)


def test_repeated_run_removes_files_it_does_not_write(
    config: CcfRegistrationConfig, out: Path, one_fit: Callable[[str], None]
) -> None:
    run_ccf_registration(config)
    accepted, rejected = (
        out / f"ccf_cortical_annotation{end}.geojson" for end in ("", ".rejected")
    )
    (out / "visualign.json").write_text("{}")
    (out / "section_s001.png").write_bytes(b"")
    (out / "notes.txt").write_text("mine")
    assert accepted.exists()

    one_fit("fail")
    run_ccf_registration(config)

    assert rejected.exists() and not accepted.exists()
    assert not (out / "visualign.json").exists()
    assert not (out / "section_s001.png").exists()
    assert (out / "notes.txt").read_text() == "mine"


def test_cells_without_a_position_get_no_region(
    config: CcfRegistrationConfig, store: Path, one_fit: Callable[[str], None]
) -> None:
    outlines = sd.read_zarr(store).shapes["cells"]
    _add(store, "shapes", cells=ShapesModel.parse(outlines.iloc[5:]))
    assert config.hints_path is not None
    everywhere = [[-1e7, -1e7], [1e7, -1e7], [1e7, 1e7], [-1e7, 1e7]]
    hints = json.loads(config.hints_path.read_text())
    config.hints_path.write_text(json.dumps({**hints, "exclude": [everywhere]}))

    run_ccf_registration(config)

    obs = sd.read_zarr(store).tables[SOURCE].obs
    lost, others = obs.iloc[:5], obs.iloc[5:]
    assert lost[[*POSITION, "ccf_border_distance_um"]].isna().all(None)
    assert (lost["ccf_parcellation_index"] == 0).all()
    assert (lost["ccf_structure"] == "outside_brain").all()
    assert not lost["ccf_region_snapped"].any()
    assert not lost["ccf_excluded"].any()
    assert others["ccf_excluded"].all()
    assert (lost["ccf_exclusion_reason"] == "none").all()
    assert (others["ccf_exclusion_reason"] == "manual").all()
    assert (others["ccf_structure"] == "excluded").all()
    assert np.isfinite(others[POSITION]).all(None)


def test_points_off_the_map_are_not_snapped_to_its_edge(
    config: CcfRegistrationConfig,
    phantom: PhantomReference,
    one_fit: Callable[[str], None],
) -> None:
    """A section cut inside the brain has regions up to the edge of its map."""
    run_ccf_registration(config)
    fit = _FITS[0].fit
    tissue = np.ones((40, 40), dtype=bool)
    mask = TissueMask(tissue, tissue, (6500.0, 5500.0), 25.0)
    section = build_section_map(fit, phantom.region_atlas, mask)
    assert (section.parcels > 0).all()
    points = np.array([[7000.0, 6000.0], [np.nan, np.nan], [30_000.0, 6000.0]])

    frame = annotate_points(fit, phantom.region_atlas, section, points)

    assert (frame["ccf_parcellation_index"] > 0).tolist() == [True, False, False]
    assert not frame["ccf_region_snapped"].any()
    assert np.isfinite(frame["ccf_border_distance_um"]).tolist() == [True, False, False]
    assert np.isfinite(frame["ccf_ap_mm"]).tolist() == [True, False, True]


def test_points_just_outside_the_brain_take_the_nearest_region(
    config: CcfRegistrationConfig,
    phantom: PhantomReference,
    one_fit: Callable[[str], None],
) -> None:
    run_ccf_registration(config)
    fit, mask = _FITS[0].fit, _FITS[0].mask
    section = build_section_map(fit, phantom.region_atlas, mask)
    row = section.parcels.shape[0] // 2
    edge = int(np.flatnonzero(section.parcels[row])[0])
    columns = np.array([edge - 5, edge - 50])
    pixels = np.column_stack([columns, [row, row]]) + 0.5
    points = pixels * section.pixel_um + np.array(section.lower_um)

    frame = annotate_points(fit, phantom.region_atlas, section, points)

    assert frame["ccf_region_snapped"].tolist() == [True, False]
    assert (frame["ccf_parcellation_index"] > 0).tolist() == [True, False]


# Replaces a table, the transcripts and the atlas files, and is killed after a
# given number of renames in the store (0: while the transcripts are staged).
_KILLED_WRITER = """
import os, signal, sys
from pathlib import Path
from typing import Any
from merxen.ccf_registration.store_io import read_table_obs, replace_store_parts
from merxen.io.spatialdata_io import spatialdata_write_lock

store, extra, stop_after = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rename, count = os.replace, 0

def die():
    os.kill(os.getpid(), signal.SIGKILL)

def counted(source, target, **options):
    global count
    rename(source, target, **options)
    count += f"{store}{os.sep}" in f"{source} {target}"
    if count and count == stop_after:
        die()

def columns(xy):
    if stop_after == 0:
        die()
    return {"ccf_ap_mm": xy[:, 0]}

os.replace = counted
with spatialdata_write_lock(store):
    obs, _ = read_table_obs(store, "table_MOSAIK_proseg")
    replace_store_parts(
        store,
        {"table_MOSAIK_proseg": obs.assign(ccf_new=1.0)},
        points_key="transcripts",
        point_columns=columns,
        files=[extra],
    )
"""


@pytest.mark.parametrize(
    ("stop_after", "missing"),
    [
        (0, None),
        (1, f"tables/{SOURCE}/obs"),
        (3, "points/transcripts/points.parquet"),
        # The last one rewrites the store's metadata, just before the commit.
        (6, None),
    ],
)
def test_killed_write_is_undone_by_the_next_lock(
    store: Path, tmp_path: Path, stop_after: int, missing: str | None
) -> None:
    extra = tmp_path / "extra.json"
    extra.write_text("{}")
    before = sd.read_zarr(store)
    obs = before.tables[SOURCE].obs.copy()
    spots = before.points["transcripts"].compute()

    killed = subprocess.run(
        [sys.executable, "-c", _KILLED_WRITER, str(store), str(extra), str(stop_after)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert killed.returncode == -signal.SIGKILL, killed.stderr
    assert store_swap_dir(store).is_dir()
    assert missing is None or not (store / missing).exists()
    assert (store / STORE_FOLDER).exists() == (stop_after == 6)
    with spatialdata_write_lock(store):
        healed = sd.read_zarr(store)
        pd.testing.assert_frame_equal(healed.tables[SOURCE].obs, obs)
        pd.testing.assert_frame_equal(healed.points["transcripts"].compute(), spots)
    assert not (store / STORE_FOLDER).exists()
    assert not store_swap_dir(store).exists()
    metadata = json.loads((store / "zarr.json").read_text())
    entries = metadata["consolidated_metadata"]["metadata"]
    assert not [key for key in entries if "ccf" in key]
