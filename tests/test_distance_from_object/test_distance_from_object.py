"""Geometry and pseudobulk tests for distance-from-object analysis."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anndata as ad
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from scipy import sparse
from shapely.geometry import Point, Polygon

from merxen.cli import main
from merxen.config import DistanceFromObjectCohortConfig, DistanceFromObjectConfig
from merxen.cortical_depth.assign_cells import CellCoordinateTable
from merxen.cortical_depth.frames import BoundaryFrameMismatchError
from merxen.distance_from_object import pipeline as distance_pipeline
from merxen.distance_from_object.annotations import (
    ObjectAnnotation,
    load_object_annotations,
)
from merxen.distance_from_object.distances import (
    assign_distances_to_objects,
    label_object_proximity,
)
from merxen.distance_from_object.pipeline import (
    run_distance_from_object,
    run_distance_from_object_cohort,
)
from merxen.distance_from_object.pseudobulk import (
    build_pair_pseudobulk,
    combine_pair_pseudobulks,
    retain_complete_pairs,
    run_paired_differential_expression,
)


def test_object_annotation_loading_preserves_types_and_ids(tmp_path: Path) -> None:
    path = tmp_path / "objects.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "object_id": "plaque_1",
                            "object_type": "Amyloid plaques",
                        },
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
                            ],
                        },
                    }
                ],
            }
        )
    )

    annotations = load_object_annotations(path)

    assert len(annotations) == 1
    assert annotations[0].object_id == "plaque_1"
    assert annotations[0].object_type == "Amyloid plaques"
    assert annotations[0].geometry.area == 100


def test_distance_assignment_uses_centroid_to_edge_and_inside_is_near() -> None:
    annotations = [
        _annotation(
            "plaque_1",
            "Amyloid plaques",
            Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
        )
    ]
    coordinates = CellCoordinateTable(
        cell_ids=pd.Index(["inside", "near", "middle", "far", "beyond"]),
        coordinates=np.asarray(
            [[5, 5], [20, 5], [70, 5], [160, 5], [250, 5]], dtype=float
        ),
        source="test",
    )

    assigned = assign_distances_to_objects(coordinates, annotations)

    assert assigned.loc["inside", "distance_to_object_edge_um"] == 5
    assert assigned.loc["inside", "signed_distance_to_object_edge_um"] == -5
    assert bool(assigned.loc["inside", "inside_object"])
    assert assigned.loc["inside", "object_proximity"] == "near"
    assert assigned.loc["near", "object_proximity"] == "near"
    assert assigned.loc["middle", "object_proximity"] == "middle"
    assert assigned.loc["far", "object_proximity"] == "far"
    assert assigned.loc["beyond", "object_proximity"] == "beyond_max"


def test_distance_assignment_handles_overlaps_and_missing_coordinates() -> None:
    annotations = [
        _annotation(
            "large",
            "Plaques",
            Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]),
        ),
        _annotation(
            "small",
            "Plaques",
            Polygon([(40, 40), (60, 40), (60, 60), (40, 60)]),
        ),
    ]
    coordinates = CellCoordinateTable(
        cell_ids=pd.Index(["overlap", "missing"]),
        coordinates=np.asarray([[50.0, 50.0], [np.nan, 2.0]]),
        source="test",
    )

    assigned = assign_distances_to_objects(coordinates, annotations)

    assert assigned.loc["overlap", "nearest_object_id"] == "small"
    assert assigned.loc["overlap", "distance_to_object_edge_um"] == 10.0
    assert bool(assigned.loc["overlap", "inside_object"])
    assert assigned.loc["missing", "distance_from_object_qc_flag"] == (
        "missing_coordinate"
    )
    assert pd.isna(assigned.loc["missing", "nearest_object_id"])


def test_proximity_threshold_boundaries() -> None:
    kwargs = {
        "is_inside": False,
        "near_distance_um": 50.0,
        "far_distance_um": 100.0,
        "max_distance_um": 200.0,
    }
    assert label_object_proximity(49.99, **kwargs) == "near"
    assert label_object_proximity(50.0, **kwargs) == "middle"
    assert label_object_proximity(100.0, **kwargs) == "far"
    assert label_object_proximity(200.0, **kwargs) == "far"
    assert label_object_proximity(200.01, **kwargs) == "beyond_max"


def test_pair_pseudobulk_uses_grey_matter_near_and_far_only(tmp_path: Path) -> None:
    table = ad.AnnData(
        X=sparse.csr_matrix(
            np.asarray(
                [
                    [1, 0],
                    [2, 1],
                    [5, 5],
                    [0, 3],
                    [100, 100],
                ],
                dtype=np.int64,
            )
        ),
        obs=pd.DataFrame(
            {"cell_id": ["c1", "c2", "c3", "c4", "c5"]},
            index=["c1", "c2", "c3", "c4", "c5"],
        ),
        var=pd.DataFrame(index=["GeneA", "GeneB"]),
    )
    assignments = pd.DataFrame(
        {
            "object_proximity": ["near", "near", "middle", "far", "far"],
            "cortical_depth_annotation": [
                "grey_matter",
                "grey_matter",
                "grey_matter",
                "grey_matter",
                "white_matter",
            ],
        },
        index=["c1", "c2", "c3", "c4", "c5"],
    )

    result = build_pair_pseudobulk(
        table,
        assignments,
        pair_id="block_1",
        included_tissue_annotations=["grey_matter"],
        min_cells=1,
    )

    assert result.obs["proximity"].tolist() == ["near", "far"]
    np.testing.assert_array_equal(result.X.toarray(), [[3, 1], [0, 3]])
    assert result.obs["cell_count"].tolist() == [2, 1]

    first_path = tmp_path / "first.h5ad"
    second_path = tmp_path / "second.h5ad"
    result.write_h5ad(first_path)
    second = result.copy()
    second.obs["pair_id"] = "block_2"
    second.obs_names = ["block_2__near", "block_2__far"]
    second.write_h5ad(second_path)
    combined = combine_pair_pseudobulks([first_path, second_path])
    paired, pair_ids = retain_complete_pairs(combined)

    assert pair_ids == ["block_1", "block_2"]
    assert paired.n_obs == 4


def test_distance_config_validates_ordered_thresholds(tmp_path: Path) -> None:
    config = DistanceFromObjectConfig.model_validate(
        {
            "pair_id": "block_1",
            "dataset_name": "block_1_XENIUM",
            "platform": "XENIUM",
            "latest_zarr_path": tmp_path / "latest.zarr",
            "output_dir": tmp_path / "out",
            "object_annotation_path": tmp_path / "objects.geojson",
            "tables": [
                {
                    "segmentation": "reseg",
                    "table_key": "table_MOSAIK_proseg",
                    "shape_key": "MOSAIK_proseg",
                }
            ],
        }
    )

    assert config.near_distance_um == 50.0
    assert config.far_distance_um == 100.0
    assert config.max_distance_um == 200.0


def test_paired_pydeseq2_smoke_returns_near_vs_far_results() -> None:
    counts = np.asarray(
        [
            [10, 50, 5, 30],
            [30, 45, 6, 31],
            [12, 55, 8, 35],
            [36, 50, 8, 32],
            [8, 40, 7, 28],
            [28, 38, 9, 29],
            [15, 60, 6, 40],
            [45, 56, 7, 38],
        ],
        dtype=np.int64,
    )
    pair_ids = ["block_1", "block_2", "block_3", "block_4"]
    obs = pd.DataFrame(
        {
            "pair_id": [pair_id for pair_id in pair_ids for _ in range(2)],
            "proximity": ["far", "near"] * len(pair_ids),
        },
        index=[f"sample_{index}" for index in range(len(counts))],
    )
    pseudobulk = ad.AnnData(
        X=sparse.csr_matrix(counts),
        obs=obs,
        var=pd.DataFrame(index=["GeneA", "GeneB", "GeneC", "GeneD"]),
    )

    result = run_paired_differential_expression(pseudobulk, n_cpus=1)

    assert set(result.index) == {"GeneA", "GeneB", "GeneC", "GeneD"}
    assert {"log2FoldChange", "pvalue", "padj"}.issubset(result.columns)
    assert result.loc["GeneA", "log2FoldChange"] > 0


def _stub_distance_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Path, Path, list[ad.AnnData]]:
    """Stage a store directory, one plaque, and an in-memory four-cell table.

    Returns the store path, the object annotation path, and the list that
    collects every table the pipeline writes back.
    """
    latest_path = tmp_path / "latest.zarr"
    latest_path.mkdir()
    object_path = tmp_path / "objects.geojson"
    object_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "object_id": "plaque_1",
                            "object_type": "Amyloid plaques",
                        },
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
                            ],
                        },
                    }
                ],
            }
        )
    )
    table = ad.AnnData(
        X=sparse.csr_matrix(
            np.asarray([[1, 0], [2, 1], [0, 3], [1, 4]], dtype=np.int64)
        ),
        obs=pd.DataFrame(
            {
                "cell_id": ["c1", "c2", "c3", "c4"],
                "cortical_depth_annotation": ["grey_matter"] * 4,
                "existing_annotation": ["A", "B", "C", "D"],
            },
            index=["c1", "c2", "c3", "c4"],
        ),
        var=pd.DataFrame(index=["GeneA", "GeneB"]),
        obsm={
            "spatial": np.asarray([[5.0, 5.0], [20.0, 5.0], [150.0, 5.0], [180.0, 5.0]])
        },
    )

    class FakeSpatialData:
        def __init__(self: FakeSpatialData) -> None:
            self.tables = {"cells": table}
            self.shapes: dict[str, object] = {}

    written_tables: list[ad.AnnData] = []
    monkeypatch.setattr(
        "merxen.distance_from_object.pipeline.sd.read_zarr",
        lambda _path: FakeSpatialData(),
    )
    monkeypatch.setattr(
        "merxen.distance_from_object.pipeline.write_or_replace_element",
        lambda _sdata, _key, _kind, value, **_kwargs: written_tables.append(value),
    )
    return latest_path, object_path, written_tables


def _stub_distance_config(
    tmp_path: Path, latest_path: Path, object_path: Path
) -> DistanceFromObjectConfig:
    return DistanceFromObjectConfig.model_validate(
        {
            "pair_id": "block_1",
            "dataset_name": "block_1_XENIUM",
            "platform": "XENIUM",
            "latest_zarr_path": latest_path,
            "output_dir": tmp_path / "out",
            "object_annotation_path": object_path,
            "tables": [{"segmentation": "reseg", "table_key": "cells"}],
            "min_cells_per_pseudobulk": 1,
        }
    )


def test_distance_pipeline_writes_sidecars_and_preserves_obs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    latest_path, object_path, written_tables = _stub_distance_store(
        monkeypatch, tmp_path
    )

    paths = run_distance_from_object(
        _stub_distance_config(tmp_path, latest_path, object_path)
    )

    assert paths["reseg_cells"].exists()
    assert paths["reseg_pseudobulk"].exists()
    pseudobulk = ad.read_h5ad(paths["reseg_pseudobulk"])
    assert pseudobulk.obs["proximity"].tolist() == ["near", "far"]
    assert len(written_tables) == 1
    assert written_tables[0].obs["existing_annotation"].tolist() == [
        "A",
        "B",
        "C",
        "D",
    ]
    assert "distance_to_object_edge_um" in written_tables[0].obs


def test_distance_records_a_skipped_depth_and_ignores_old_labels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The stub table holds grey-matter labels of an earlier registration."""
    latest_path, object_path, written_tables = _stub_distance_store(
        monkeypatch, tmp_path
    )
    config = _stub_distance_config(tmp_path, latest_path, object_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {**config.model_dump(mode="json"), "cortical_depth_skipped": True},
        )
    )

    result = CliRunner().invoke(
        main, ["distance-from-object", "--config", str(config_path)]
    )

    assert result.exit_code == 0, result.output
    assert written_tables == []
    assert not list(config.output_dir.rglob("pseudobulk_counts.h5ad"))
    summary = json.loads(
        (config.output_dir / "distance_from_object_summary.json").read_text()
    )
    assert summary["status"] == "skipped"
    assert summary["reason"] == "cortical_depth_skipped"
    assert summary["pair_id"] == "block_1"

    cohort = run_distance_from_object_cohort(
        DistanceFromObjectCohortConfig(
            platform="XENIUM",
            annotation_output_dirs=[config.output_dir],
            output_dir=tmp_path / "cohort",
            segmentations=["reseg"],
        )
    )
    segmentations = json.loads(cohort["summary"].read_text())["segmentations"]
    assert segmentations["reseg"]["reason"] == "no_pair_pseudobulk_files"


def test_distance_write_back_serializes_with_another_store_writer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    store_lock_contention: Any,
) -> None:
    """The write-back waits for a writer holding the store lock through another
    staged symlink, and keeps the lock from its read until the table is written."""
    latest_path, object_path, written_tables = _stub_distance_store(
        monkeypatch, tmp_path
    )

    store_lock_contention.run(
        lambda staged: run_distance_from_object(
            _stub_distance_config(tmp_path, staged, object_path)
        ),
        latest_path,
        reads=[(distance_pipeline.sd, "read_zarr")],
        persists=[(distance_pipeline, "write_or_replace_element")],
    )

    assert len(written_tables) == 1


def _aligned_merscope_store(*, with_table_spatial: bool) -> tuple[Any, ad.AnnData]:
    """MERSCOPE store holding native shapes and an aligned variant mirrored in
    x plus a 3 mm offset (the shape of the real native -> Xenium affine)."""
    cells = {
        "c1": (5.0, 5.0),
        "c2": (20.0, 5.0),
        "c3": (150.0, 5.0),
        "c4": (180.0, 5.0),
    }

    def shapes(points: dict[str, tuple[float, float]]) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame(
            geometry=[Point(xy).buffer(1.0) for xy in points.values()],
            index=pd.Index(list(points)),
        )

    table = ad.AnnData(
        X=sparse.csr_matrix(
            np.asarray([[1, 0], [2, 1], [0, 3], [1, 4]], dtype=np.int64)
        ),
        obs=pd.DataFrame(
            {
                "cell_id": list(cells),
                "region": pd.Categorical(["MOSAIK_proseg"] * len(cells)),
                "cortical_depth_annotation": ["grey_matter"] * len(cells),
            },
            index=list(cells),
        ),
        var=pd.DataFrame(index=["GeneA", "GeneB"]),
    )
    table.uns["spatialdata_attrs"] = {
        "region": "MOSAIK_proseg",
        "region_key": "region",
        "instance_key": "cell_id",
    }
    if with_table_spatial:
        table.obsm["spatial"] = np.asarray(list(cells.values()))
    store = SimpleNamespace(
        tables={"table_MOSAIK_proseg": table},
        shapes={
            "MOSAIK_proseg": shapes(cells),
            "MOSAIK_proseg_aligned_nonrigid": shapes(
                {key: (5000.0 - x, y + 3000.0) for key, (x, y) in cells.items()}
            ),
        },
    )
    return store, table


def _merscope_distance_config(tmp_path: Path) -> DistanceFromObjectConfig:
    latest_path = tmp_path / "latest.zarr"
    latest_path.mkdir()
    object_path = tmp_path / "objects.geojson"
    object_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"object_id": "p1", "object_type": "plaque"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
                            ],
                        },
                    }
                ],
            }
        )
    )
    return DistanceFromObjectConfig.model_validate(
        {
            "pair_id": "block_1",
            "dataset_name": "block_1_MERSCOPE",
            "platform": "MERSCOPE",
            "latest_zarr_path": latest_path,
            "output_dir": tmp_path / "out",
            "object_annotation_path": object_path,
            "tables": [
                {
                    "segmentation": "cellpose",
                    "table_key": "table_MOSAIK_proseg",
                    "shape_key": "MOSAIK_proseg",
                }
            ],
            "min_cells_per_pseudobulk": 1,
        }
    )


def test_distance_refuses_aligned_merscope_cells(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A MERSCOPE table without obsm['spatial'] on an aligned store would be
    read from the mirrored aligned element; refused until the object frame
    is explicit."""
    store, _ = _aligned_merscope_store(with_table_spatial=False)
    monkeypatch.setattr(
        "merxen.distance_from_object.pipeline.sd.read_zarr", lambda _path: store
    )

    with pytest.raises(BoundaryFrameMismatchError, match="aligned element"):
        run_distance_from_object(_merscope_distance_config(tmp_path))


def test_distance_native_merscope_table_keeps_its_native_region(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A MERSCOPE table with obsm['spatial'] is read in the native frame and
    written back with its native region, not the aligned element."""
    store, _ = _aligned_merscope_store(with_table_spatial=True)
    written: list[ad.AnnData] = []
    monkeypatch.setattr(
        "merxen.distance_from_object.pipeline.sd.read_zarr", lambda _path: store
    )
    monkeypatch.setattr(
        "merxen.distance_from_object.pipeline.write_or_replace_element",
        lambda _sdata, _key, _kind, value, **_kwargs: written.append(value),
    )

    paths = run_distance_from_object(_merscope_distance_config(tmp_path))

    cells = pd.read_parquet(paths["cellpose_cells"])
    np.testing.assert_allclose(cells["x"], [5.0, 20.0, 150.0, 180.0])
    assert cells["inside_object"].tolist() == [True, False, False, False]
    assert len(written) == 1
    assert written[0].uns["spatialdata_attrs"]["region"] == "MOSAIK_proseg"


def test_distance_cohort_pipeline_discovers_pair_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pair_roots: list[Path] = []
    for pair_id, offset in (("block_1", 0), ("block_2", 5)):
        root = tmp_path / pair_id / "distance_from_object_out"
        segmentation_dir = root / "reseg"
        segmentation_dir.mkdir(parents=True)
        pair_roots.append(root)
        pseudobulk = ad.AnnData(
            X=sparse.csr_matrix(
                np.asarray([[10 + offset, 5], [30 + offset, 6]], dtype=np.int64)
            ),
            obs=pd.DataFrame(
                {
                    "pair_id": [pair_id, pair_id],
                    "proximity": ["far", "near"],
                    "cell_count": [20, 20],
                },
                index=[f"{pair_id}__far", f"{pair_id}__near"],
            ),
            var=pd.DataFrame(index=["GeneA", "GeneB"]),
        )
        pseudobulk.layers["counts"] = pseudobulk.X.copy()
        pseudobulk.write_h5ad(segmentation_dir / "pseudobulk_counts.h5ad")

    fake_results = pd.DataFrame(
        {
            "baseMean": [10.0, 5.0],
            "log2FoldChange": [1.0, -0.25],
            "pvalue": [0.01, 0.5],
            "padj": [0.02, 0.5],
        },
        index=pd.Index(["GeneA", "GeneB"], name="gene"),
    )
    monkeypatch.setattr(
        "merxen.distance_from_object.pipeline.run_paired_differential_expression",
        lambda _table, n_cpus=None: fake_results,
    )
    config = DistanceFromObjectCohortConfig(
        platform="XENIUM",
        annotation_output_dirs=pair_roots,
        output_dir=tmp_path / "cohort",
        segmentations=["reseg"],
        min_pairs=2,
        n_cpus=1,
    )

    paths = run_distance_from_object_cohort(config)

    assert paths["reseg_differential_expression"].exists()
    assert paths["reseg_differential_expression_parquet"].exists()
    assert paths["reseg_volcano"].exists()
    summary = json.loads(paths["summary"].read_text())
    assert summary["segmentations"]["reseg"]["status"] == "complete"
    assert summary["segmentations"]["reseg"]["complete_pair_ids"] == [
        "block_1",
        "block_2",
    ]


def _annotation(
    object_id: str,
    object_type: str,
    geometry: Polygon,
) -> ObjectAnnotation:
    return ObjectAnnotation(
        object_id=object_id,
        object_type=object_type,
        geometry=geometry,
    )
