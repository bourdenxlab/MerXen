"""Preparation and loading of the CCF reference."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from merxen.ccf_registration import atlas as atlas_module
from merxen.ccf_registration import reference
from merxen.ccf_registration.atlas import REGION_LEVELS, CcfAtlas, prepare_atlas
from merxen.ccf_registration.reference import (
    MANIFEST,
    CcfReference,
    fetch_reference_files,
    read_reference_cells,
)

from .conftest import phantom_parcels


def test_open_explains_how_to_prepare_a_missing_reference(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare-ccf-reference"):
        CcfReference.open(tmp_path)


def test_open_refuses_another_version(tmp_path: Path) -> None:
    (tmp_path / MANIFEST).write_text(json.dumps({"version": 99}))
    with pytest.raises(ValueError, match="version 99"):
        CcfReference.open(tmp_path)


def test_fetch_checks_and_downloads_pinned_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"atlas")
    digest = hashlib.md5(b"atlas", usedforsecurity=False).hexdigest()
    entry = (source.as_uri(), "sub/file.bin", 5, digest)
    monkeypatch.setattr(reference, "CCF_FILES", (entry,))
    raw = tmp_path / "raw"

    with pytest.raises(FileNotFoundError, match="Missing CCF input"):
        fetch_reference_files(raw, download=False)
    fetch_reference_files(raw)
    assert (raw / "sub/file.bin").read_bytes() == b"atlas"

    (raw / "sub/file.bin").write_bytes(b"other")
    with pytest.raises(ValueError, match="pinned checksum"):
        fetch_reference_files(raw)


def test_reference_cells_without_a_position_are_left_out(tmp_path: Path) -> None:
    folder = tmp_path / "zhuang/Zhuang-ABCA-2"
    folder.mkdir(parents=True)
    pd.DataFrame({"cell_label": ["1", "2", "3"], "subclass": ["a", "b", "c"]}).to_csv(
        folder / "cell_metadata_with_cluster_annotation.csv", index=False
    )
    pd.DataFrame(
        {
            "cell_label": ["1", "3"],
            "x": [5.0, 0.0],
            "y": [4.0, 0.0],
            "z": [3.0, 0.0],
            "parcellation_index": [7, 0],
        }
    ).to_csv(folder / "ccf_coordinates.csv", index=False)

    cells = read_reference_cells(tmp_path, "2")

    assert cells["subclass"].tolist() == ["a"]
    assert cells["x_ccf"].tolist() == [5.0]


def _write_nifti(path: Path, values: np.ndarray) -> None:
    header = np.zeros(352, dtype=np.uint8)
    header[:4] = np.frombuffer(np.int32(348).tobytes(), np.uint8)
    dims = np.array([3, *values.shape, 1, 1, 1, 1], dtype=np.int16)
    header[40:56] = np.frombuffer(dims.tobytes(), np.uint8)
    code = {np.dtype(np.int32): 8, np.dtype(np.uint16): 512}[values.dtype]
    header[70:72] = np.frombuffer(np.int16(code).tobytes(), np.uint8)
    bits = np.int16(values.dtype.itemsize * 8)
    header[72:74] = np.frombuffer(bits.tobytes(), np.uint8)
    header[108:112] = np.frombuffer(np.float32(352).tobytes(), np.uint8)
    header[112:116] = np.frombuffer(np.float32(1).tobytes(), np.uint8)
    header[344:348] = np.frombuffer(b"n+1\0", np.uint8)
    with gzip.open(path, "wb") as stream:
        stream.write(header.tobytes() + values.tobytes(order="F"))


def test_prepared_atlas_looks_up_regions_and_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voxel = 0.2
    monkeypatch.setattr(atlas_module, "VOXEL_MM", voxel)
    shape = (66, 40, 57)
    # An odd width has no symmetric split, so one column is dropped.
    shape = (shape[0], shape[1], 56)
    grid = (np.stack(np.indices(shape), -1) + 0.5) * voxel
    grid[..., 2] += 5.7 - shape[2] * voxel / 2
    annotation = phantom_parcels(grid).astype(np.int32)
    monkeypatch.setattr(atlas_module, "CCF_MIDLINE_ML_MM", shape[2] * voxel / 2)
    _write_nifti(tmp_path / "annotation.nii.gz", annotation)
    laplacian = np.full(shape, 0.25, dtype=np.float32)
    header = (
        "NRRD0004\ntype: float\ndimension: 3\n"
        f"sizes: {shape[0]} {shape[1]} {shape[2]}\nendian: little\nencoding: gzip\n\n"
    )
    (tmp_path / "laplacian.nrrd").write_bytes(
        header.encode() + gzip.compress(laplacian.tobytes(order="F"))
    )
    index = pd.Index(range(8), name="parcellation_index")
    names = ["x", "Isocortex", "Isocortex", "OLF", "fiber tracts", "STR", "TH", "MB"]
    stem = "parcellation_to_parcellation_term_membership"
    for kind, suffix in (("acronym", ""), ("name", ""), ("color", "_color")):
        value = ["#123456"] * 8 if kind == "color" else names
        frame = pd.DataFrame({f"{level}{suffix}": value for level in REGION_LEVELS})
        frame.set_index(index).to_csv(tmp_path / f"{stem}_{kind}.csv")

    prepare_atlas(
        tmp_path / "annotation.nii.gz",
        tmp_path / "laplacian.nrrd",
        tmp_path,
        tmp_path / "prepared",
    )
    atlas = CcfAtlas.load(tmp_path / "prepared")

    middle = shape[2] // 2
    np.testing.assert_array_equal(atlas.parcels, annotation[:, :, middle:])
    cortex = np.isin(atlas.parcels, [1, 2])
    assert cortex.any()
    assert set(np.unique(np.asarray(atlas.depth)[cortex])) == {round(0.25 * 254)}
    assert set(np.unique(np.asarray(atlas.depth)[~cortex])) == {255}
    assert atlas.terms.loc[1, "division"] == "Isocortex"
