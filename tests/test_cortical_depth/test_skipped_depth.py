"""A section without atlas lines is skipped and keeps no earlier depth."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import spatialdata as sd
from click.testing import CliRunner

from merxen.cli import main
from merxen.config import CorticalDepthConfig
from merxen.cortical_depth import pipeline as depth_pipeline
from merxen.cortical_depth.assign_cells import CORTICAL_DEPTH_COLUMNS
from merxen.cortical_depth.config import CorticalDepthStageConfig
from merxen.cortical_depth.frames import DEPTH_PROVENANCE_UNS_KEY
from merxen.cortical_depth.pipeline import SKIPPED_FILE, run_cortical_depth

from .test_frames import TABLE, _config, _write_boundaries, _write_store

CLUSTERED = f"{TABLE}_clustering_squidpy"


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A store with depth from an earlier run, also copied by clustering."""
    path = _write_store(tmp_path, platform="XENIUM", attrs={}, with_aligned=False)
    lines = _write_boundaries(tmp_path / "earlier.geojson", mirrored=False)
    run_cortical_depth(
        _config(
            tmp_path / "earlier",
            lines,
            zarr_path=path,
            platform="XENIUM",
            write_spatialdata_table=True,
        )
    )
    sdata = sd.read_zarr(path)
    clustered = sdata.tables[TABLE].copy()
    clustered.obs["broad_class"] = "Astrocyte"
    sdata.tables[CLUSTERED] = clustered
    sdata.write_element(CLUSTERED)
    return path


def _skip_config(folder: Path, store: Path, **changes: Any) -> CorticalDepthStageConfig:
    values = _config(
        folder / "out",
        folder / "never_written.geojson",
        zarr_path=store,
        platform="XENIUM",
        write_spatialdata_table=True,
    ).model_dump()
    return CorticalDepthStageConfig.model_validate(
        {**values, "skip_without_annotation": True, **changes}
    )


def test_skip_removes_the_depth_of_an_earlier_run(tmp_path: Path, store: Path) -> None:
    before = sd.read_zarr(store).tables
    assert "laplace_depth" in before[TABLE].obs
    assert "laplace_depth" in before[CLUSTERED].obs

    paths = run_cortical_depth(_skip_config(tmp_path, store))

    after = sd.read_zarr(store).tables
    for key in (TABLE, CLUSTERED):
        expected = before[key].obs.drop(columns=CORTICAL_DEPTH_COLUMNS)
        assert list(after[key].obs) == list(expected)
        assert list(after[key].obs_names) == list(before[key].obs_names)
        assert DEPTH_PROVENANCE_UNS_KEY not in after[key].uns
        assert (after[key].X == before[key].X).all()
        attributes = after[key].uns["spatialdata_attrs"]
        assert attributes == before[key].uns["spatialdata_attrs"]
    record = json.loads(paths["skipped"].read_text())
    assert paths["skipped"].name == SKIPPED_FILE
    assert record["tables_cleared"] == [TABLE, CLUSTERED]


def test_second_skip_rewrites_no_table(
    tmp_path: Path, store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_cortical_depth(_skip_config(tmp_path, store))

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("nothing is left to remove")

    monkeypatch.setattr(depth_pipeline, "write_or_replace_element", refuse)
    paths = run_cortical_depth(_skip_config(tmp_path, store))

    assert json.loads(paths["skipped"].read_text())["tables_cleared"] == []


def test_skip_leaves_the_store_alone_when_it_may_not_write(
    tmp_path: Path, store: Path
) -> None:
    run_cortical_depth(_skip_config(tmp_path, store, write_spatialdata_table=False))

    assert "laplace_depth" in sd.read_zarr(store).tables[TABLE].obs


def test_skip_waits_for_another_store_writer(
    tmp_path: Path, store: Path, store_lock_contention: Any
) -> None:
    store_lock_contention.run(
        lambda staged: run_cortical_depth(_skip_config(tmp_path, staged)),
        store,
        reads=[(sd, "read_zarr")],
        persists=[(depth_pipeline, "write_or_replace_element")],
    )

    assert "laplace_depth" not in sd.read_zarr(store).tables[TABLE].obs


def test_command_line_reads_the_switch(tmp_path: Path, store: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(_skip_config(tmp_path, store).model_dump_json())

    result = CliRunner().invoke(main, ["compute-cortical-depth", "--config", str(path)])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / SKIPPED_FILE).is_file()


def test_missing_hand_drawn_lines_are_still_an_error(
    tmp_path: Path, store: Path
) -> None:
    config = CorticalDepthConfig.model_validate(
        _skip_config(tmp_path, store, skip_without_annotation=False).model_dump(
            exclude={"skip_without_annotation"}
        )
    )

    with pytest.raises(FileNotFoundError, match="never_written"):
        run_cortical_depth(config)


def test_a_later_success_removes_the_skip_record(tmp_path: Path, store: Path) -> None:
    run_cortical_depth(_skip_config(tmp_path, store))
    lines = _write_boundaries(tmp_path / "later.geojson", mirrored=False)

    run_cortical_depth(_skip_config(tmp_path, store, annotation_path=lines))

    assert not (tmp_path / "out" / SKIPPED_FILE).exists()
    assert "laplace_depth" in sd.read_zarr(store).tables[TABLE].obs
