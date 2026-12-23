"""A small artificial brain on the CCF grid, for tests without the Allen data."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from merxen.ccf_registration import atlas as atlas_module
from merxen.ccf_registration.atlas import REGION_LEVELS, CcfAtlas
from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.density import TypeVolumes, build_type_volumes
from merxen.ccf_registration.outline import brain_fraction
from merxen.ccf_registration.pose import Pose
from merxen.ccf_registration.region_prior import (
    build_region_volumes,
    region_type_table,
)

VOXEL_MM = 0.05
DIVISIONS = {
    0: "outside_brain",
    1: "Isocortex",
    2: "Isocortex",
    3: "OLF",
    4: "fiber tracts",
    5: "STR",
    6: "TH",
    7: "MB",
}
TYPES = [f"type {parcel}{end}" for parcel in range(1, 8) for end in "ab"]


def _radius(points: np.ndarray) -> np.ndarray:
    centre = np.array([6.6, 4.0, CCF_MIDLINE_ML_MM])
    return np.linalg.norm((points - centre) / np.array([6.0, 3.4, 5.2]), axis=-1)


def phantom_parcels(points: np.ndarray) -> np.ndarray:
    """Return the parcel of CCF points: cortex, white matter and a core."""
    radius = _radius(points)
    ap, dv = points[..., 0], points[..., 1]
    parcels = np.select([ap < 5, ap < 8], [5, 6], default=7)
    parcels = np.where(radius > 0.72, 4, parcels)
    cortex = np.where(radius > 0.9, 1, 2)
    parcels = np.where(radius > 0.8, np.where(dv < 4.5, cortex, 3), parcels)
    return np.where(radius > 1, 0, parcels)


def phantom_types(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw a cell type for in-brain points; the mixture changes along AP."""
    late = rng.random(len(points)) < points[:, 0] / 13.2
    return (phantom_parcels(points) - 1) * 2 + late


@dataclass
class PhantomReference:
    """Stand-in for a prepared CCF reference on the CPU."""

    pyramid: list[TypeVolumes]
    region: TypeVolumes
    inside: tuple[torch.Tensor, float]
    region_atlas: CcfAtlas

    def search_volumes(self, _device: str) -> list[TypeVolumes]:
        return self.pyramid

    def region_volumes(self, _device: str) -> TypeVolumes:
        return self.region

    def brain(self, _device: str) -> tuple[torch.Tensor, float]:
        return self.inside

    def atlas(self) -> CcfAtlas:
        return self.region_atlas


@pytest.fixture(autouse=True, scope="session")
def few_threads() -> Iterator[None]:
    """Keep parallel test workers from each using every core."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(4, before))
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="session")
def phantom(few_threads: None) -> PhantomReference:
    """Build the reference volumes of the artificial brain."""
    rng = np.random.default_rng(0)
    cells = rng.random((400_000, 3)) * np.array([13.2, 8.0, 11.4])
    cells = cells[phantom_parcels(cells) > 0]
    codes = phantom_types(cells, rng).astype(np.int64)
    levels: list[dict] = [
        {"voxel_mm": 0.2, "fine_sigma_mm": (0.35, 0.3, 0.3), "coarse_sigma_mm": 0.8},
        {"voxel_mm": 0.1, "fine_sigma_mm": (0.2, 0.15, 0.15), "coarse_sigma_mm": 0.4},
        {"voxel_mm": 0.1, "fine_sigma_mm": (0.1, 0.1, 0.1)},
    ]
    pyramid = [
        build_type_volumes(cells, codes, TYPES, device="cpu", **level)
        for level in levels
    ]
    shape = (264, 160, 228)
    grid = (np.stack(np.indices(shape), -1) + 0.5) * VOXEL_MM
    annotation = phantom_parcels(grid).astype(np.uint16)
    table = region_type_table(
        phantom_parcels(cells), codes, len(DIVISIONS), len(TYPES), np.arange(8)
    )
    middle = shape[2] // 2
    depth = np.full((*shape[:2], middle), 255, dtype=np.uint8)
    cortex = np.isin(annotation[:, :, middle:], [1, 2])
    radius = _radius(grid[:, :, middle:])
    depth[cortex] = np.round(np.clip((1 - radius[cortex]) / 0.2, 0, 1) * 254)
    terms = pd.DataFrame(
        {
            level: [
                name if level != "structure" else f"{name}-{index}"
                for index, name in DIVISIONS.items()
            ]
            for level in REGION_LEVELS
        }
    )
    terms.loc[0] = "outside_brain"
    colors = pd.DataFrame({level: ["#336699"] * 8 for level in REGION_LEVELS})
    return PhantomReference(
        pyramid,
        build_region_volumes(annotation, VOXEL_MM, table, pyramid[-1]),
        brain_fraction(annotation, VOXEL_MM, device="cpu"),
        CcfAtlas(annotation[:, :, middle:], depth, terms, terms, colors),
    )


@pytest.fixture(autouse=True)
def coarse_atlas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the artificial atlas at its own, coarser voxel size."""
    monkeypatch.setattr(atlas_module, "VOXEL_MM", VOXEL_MM)


@dataclass
class PhantomSection:
    """Cells cut from the artificial brain along a known plane."""

    xy_um: np.ndarray
    subclass: np.ndarray
    ccf_mm: np.ndarray
    pose: Pose


def cut_section(
    orientation: str = "coronal",
    *,
    centre: tuple[float, float, float] = (6.0, 4.0, CCF_MIDLINE_ML_MM),
    rotation: float = 0.5,
    tilt: float = 0.08,
    n: int = 30_000,
    seed: int = 1,
) -> PhantomSection:
    """Cut a plane and place its cells in section microns."""
    rng = np.random.default_rng(seed)
    params = np.array([*centre, rotation, tilt, -tilt / 2, 0.0, 0.0, 0.0])
    pose = Pose(orientation, params, np.array([7000.0, 6000.0]), 0.0)
    xy_um = pose.origin_um + (rng.random((n * 2, 2)) - 0.5) * 13_000
    ccf_mm = pose.apply(xy_um)
    inside = phantom_parcels(ccf_mm) > 0
    xy_um, ccf_mm = xy_um[inside][:n], ccf_mm[inside][:n]
    names = np.array(TYPES)[phantom_types(ccf_mm, rng).astype(int)]
    return PhantomSection(xy_um, names, ccf_mm, pose)


@pytest.fixture
def section() -> PhantomSection:
    """A tilted coronal section."""
    return cut_section()


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """An empty output folder."""
    folder = tmp_path / "out"
    folder.mkdir()
    return folder
