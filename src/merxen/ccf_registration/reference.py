"""Build the prepared CCF reference once, and load it for registrations."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from merxen.ccf_registration.atlas import CcfAtlas, prepare_atlas
from merxen.ccf_registration.density import TypeVolumes, build_type_volumes
from merxen.ccf_registration.image_term import NisslVolume
from merxen.ccf_registration.outline import brain_fraction
from merxen.ccf_registration.reference_files import CCF_FILES
from merxen.ccf_registration.region_prior import (
    build_region_volumes,
    region_type_table,
)
from merxen.ccf_registration.volume_files import read_nifti, read_nrrd

logger = logging.getLogger(__name__)

REFERENCE_VERSION = 1
MANIFEST = "ccf_reference.json"
_BLOCK = 8 * 1024 * 1024
_ANIMALS = ("638850", "1", "2", "3", "4")
# Strongly smoothed to fine; the last one also seeds the region volumes.
_LEVELS: tuple[dict[str, object], ...] = (
    {
        "voxel_mm": 0.2,
        "fine_sigma_mm": (0.35, 0.3, 0.3),
        "coarse_sigma_mm": 0.8,
        "coarse_weight": 0.05,
    },
    {
        "voxel_mm": 0.1,
        "fine_sigma_mm": (0.2, 0.15, 0.15),
        "coarse_sigma_mm": 0.4,
    },
    {},
)


@dataclass(frozen=True)
class CcfReference:
    """A prepared reference folder."""

    directory: Path

    @classmethod
    def open(cls, directory: Path | str) -> CcfReference:
        """Check the manifest of a prepared folder.

        Raises:
            FileNotFoundError: If the folder has not been prepared.
            ValueError: If it was prepared by an incompatible version.
        """
        root = Path(directory)
        manifest = root / MANIFEST
        if not manifest.is_file():
            raise FileNotFoundError(
                f"No prepared CCF reference in {root}; run "
                "'merxen prepare-ccf-reference' first"
            )
        version = json.loads(manifest.read_text())["version"]
        if version != REFERENCE_VERSION:
            raise ValueError(f"CCF reference version {version} is not supported")
        return cls(root)

    def atlas(self) -> CcfAtlas:
        """Return the region annotation."""
        return CcfAtlas.load(self.directory)

    def _volumes(self, name: str, device: str | torch.device) -> TypeVolumes:
        content = torch.load(
            self.directory / f"{name}.pt", mmap=True, weights_only=True
        )
        arguments: dict[str, Any] = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in content.items()
        }
        arguments["types"] = list(arguments["types"])
        return TypeVolumes(**arguments)

    def search_volumes(self, device: str | torch.device) -> list[TypeVolumes]:
        """Return the pyramid of the plane search."""
        return [
            self._volumes(f"types_level{index}", device)
            for index in range(len(_LEVELS))
        ]

    def region_volumes(self, device: str | torch.device) -> TypeVolumes:
        """Return the annotation-anchored volumes of the warp."""
        return self._volumes("types_region", device)

    def brain(self, device: str | torch.device) -> tuple[torch.Tensor, float]:
        """Return the brain inside fraction and its voxel edge."""
        content = torch.load(self.directory / "brain.pt", weights_only=True)
        return content["values"].to(device), float(content["voxel_mm"])

    def nissl(self, device: str | torch.device) -> NisslVolume:
        """Return the half-brain Nissl volume."""
        content = torch.load(self.directory / "nissl.pt", weights_only=True)
        return NisslVolume(content["values"].to(device), float(content["voxel_mm"]))


def fetch_reference_files(raw: Path, *, download: bool = True) -> None:
    """Make sure every pinned input exists in ``raw`` with the right checksum.

    Args:
        raw: Folder of the public files.
        download: Fetch missing files; otherwise they are an error.

    Raises:
        FileNotFoundError: If a file is missing and ``download`` is false.
        ValueError: If a checksum does not match.
    """
    for url, relative, size, digest in CCF_FILES:
        path = raw / relative
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"Missing CCF input: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            logger.info("Downloading %s (%.0f MB)", relative, size / 1e6)
            with (
                urllib.request.urlopen(url, timeout=60) as response,
                partial.open("wb") as stream,
            ):
                while block := response.read(_BLOCK):
                    stream.write(block)
            _verify(partial, size, digest)
            os.replace(partial, path)
        else:
            _verify(path, size, digest)


def _verify(path: Path, size: int, digest: str) -> None:
    if path.stat().st_size != size:
        raise ValueError(f"{path} has {path.stat().st_size} bytes, expected {size}")
    checksum = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        while block := stream.read(_BLOCK):
            checksum.update(block)
    if checksum.hexdigest() != digest:
        raise ValueError(f"{path} does not match its pinned checksum")


def read_reference_cells(raw: Path, animal: str) -> pd.DataFrame:
    """Read the CCF-registered cells of one MERFISH animal.

    Args:
        raw: Folder of the public files.
        animal: ``638850`` or the number of a Zhuang data set.

    Returns:
        Subclass, CCF position in millimetres and parcellation index.
    """
    ccf = ["x_ccf", "y_ccf", "z_ccf"]
    if animal == "638850":
        cells = pd.read_csv(
            raw / "merfish_638850/cell_metadata_with_parcellation_annotation.csv",
            usecols=["subclass", *ccf, "parcellation_index"],
            engine="pyarrow",
        )
    else:
        folder = raw / f"zhuang/Zhuang-ABCA-{animal}"
        cells = pd.read_csv(
            folder / "cell_metadata_with_cluster_annotation.csv",
            usecols=["cell_label", "subclass"],
            dtype={"cell_label": str},
            engine="pyarrow",
        )
        positions = pd.read_csv(
            folder / "ccf_coordinates.csv",
            dtype={"cell_label": str},
            engine="pyarrow",
        ).rename(columns=dict(zip("xyz", ccf, strict=True)))
        cells = cells.merge(positions, on="cell_label").drop(columns="cell_label")
    placed = cells["x_ccf"].notna() & (cells[ccf].abs().sum(axis=1) > 0)
    return cells[placed].reset_index(drop=True)


def prepare_reference(
    raw: Path, output: Path, *, download: bool = True, device: str = "cuda"
) -> Path:
    """Build every file a registration reads.

    Args:
        raw: Folder of the public files (about 4.5 GB).
        output: Prepared folder (about 8.5 GB).
        download: Fetch missing public files.
        device: Torch device; building needs about 7 GB of GPU memory.

    Returns:
        The manifest path.
    """
    fetch_reference_files(raw, download=download)
    output.mkdir(parents=True, exist_ok=True)
    (output / MANIFEST).unlink(missing_ok=True)
    allen = raw / "allen_ccf_2020"
    prepare_atlas(
        allen / "annotation_10.nii.gz",
        raw / "cortical_coordinates_2017/laplacian_10.nrrd",
        allen,
        output,
    )
    annotation = read_nifti(allen / "annotation_25.nii.gz")
    values, voxel_mm = brain_fraction(annotation, 0.025, device=device)
    torch.save({"values": values.cpu(), "voxel_mm": voxel_mm}, output / "brain.pt")
    nissl = NisslVolume.from_array(
        read_nrrd(raw / "bbp_nissl/ara_bbp_nisslCOR_25.nrrd"), 0.025, device
    )
    torch.save(
        {"values": nissl.values.cpu(), "voxel_mm": nissl.voxel_mm},
        output / "nissl.pt",
    )
    del nissl, values
    tables = [read_reference_cells(raw, animal) for animal in _ANIMALS]
    animals = np.repeat(np.arange(len(tables)), [len(table) for table in tables])
    cells = pd.concat(tables, ignore_index=True)
    types = sorted(cells["subclass"].astype(str).unique())
    codes = pd.Categorical(cells["subclass"].astype(str), categories=types).codes
    positions = cells[["x_ccf", "y_ccf", "z_ccf"]].to_numpy(np.float32)
    fine: TypeVolumes | None = None
    for index, settings in enumerate(_LEVELS):
        fine = build_type_volumes(
            positions,
            codes.astype(np.int64),
            types,
            animal_codes=animals,
            device=device,
            **settings,  # type: ignore[arg-type]
        )
        _save_volumes(fine, output / f"types_level{index}.pt")
    assert fine is not None
    terms = pd.read_parquet(output / "terms_acronym.parquet")
    n_parcels = int(max(terms.index.max(), annotation.max())) + 1
    parent = np.zeros(n_parcels, dtype=np.int64)
    parent[terms.index] = pd.factorize(terms["structure"])[0] + 1
    table = region_type_table(
        cells["parcellation_index"].to_numpy(np.int64),
        codes.astype(np.int64),
        n_parcels,
        len(types),
        parent,
    )
    region = build_region_volumes(annotation, 0.025, table, fine)
    del fine
    _save_volumes(region, output / "types_region.pt")
    manifest = {
        "version": REFERENCE_VERSION,
        "animals": list(_ANIMALS),
        "n_cells": len(cells),
        "n_types": len(types),
        "inputs": {relative: digest for _, relative, _, digest in CCF_FILES},
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return output / MANIFEST


def _save_volumes(volumes: TypeVolumes, path: Path) -> None:
    content = {
        key: value.cpu() if torch.is_tensor(value) else value
        for key, value in vars(volumes).items()
    }
    torch.save(content, path)
