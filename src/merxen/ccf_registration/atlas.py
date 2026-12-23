"""Region annotation and cortical coordinates of the CCFv3 at 10 um."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.volume_files import read_nifti, read_nrrd

REGION_LEVELS = ("category", "division", "structure", "substructure")
OUTSIDE = "outside_brain"
VOXEL_MM = 0.01


@dataclass(frozen=True)
class CcfAtlas:
    """Half-brain CCF volumes; the last axis is the distance from the midline.

    The 2020 annotation is mirror-symmetric at 10 um, so one half is enough.

    Attributes:
        parcels: ``[ap, dv, |ml|]`` parcellation index, 0 outside the brain.
        depth: Laplacian cortical depth scaled to 0 (pia) - 254 (white matter);
            255 outside the isocortex.
        terms: Acronym of every level per parcellation index.
        names: Full names, same layout.
        colors: Hex colours, same layout.
    """

    parcels: np.ndarray
    depth: np.ndarray
    terms: pd.DataFrame
    names: pd.DataFrame
    colors: pd.DataFrame

    @classmethod
    def load(cls, directory: Path | str) -> CcfAtlas:
        """Open an atlas written by ``prepare_atlas`` without reading it all."""
        root = Path(directory)
        frames = [
            pd.read_parquet(root / f"terms_{kind}.parquet")
            for kind in ("acronym", "name", "color")
        ]
        return cls(
            np.load(root / "parcels_10.npy", mmap_mode="r"),
            np.load(root / "cortical_depth_10.npy", mmap_mode="r"),
            *frames,
        )

    def _voxels(self, points_mm: np.ndarray) -> tuple[tuple[np.ndarray, ...], ...]:
        """Return the valid mask and voxel indices of CCF points."""
        points = np.asarray(points_mm, dtype=np.float64)
        folded = points.copy()
        folded[:, 2] = np.abs(points[:, 2] - CCF_MIDLINE_ML_MM)
        index = np.floor(folded / VOXEL_MM).astype(np.int64)
        shape = np.array(self.parcels.shape)
        inside = np.asarray(((index >= 0) & (index < shape)).all(1))
        return (inside,), tuple(index[inside].T)

    def parcel_at(self, points_mm: np.ndarray) -> np.ndarray:
        """Return the parcellation index at CCF points, 0 outside the brain."""
        (inside,), where = self._voxels(points_mm)
        out = np.zeros(len(points_mm), dtype=np.int32)
        out[inside] = self.parcels[where]
        return out

    def cortical_depth_at(self, points_mm: np.ndarray) -> np.ndarray:
        """Return the isocortical depth 0 (pia) to 1 (white matter), else NaN."""
        (inside,), where = self._voxels(points_mm)
        out = np.full(len(points_mm), np.nan, dtype=np.float32)
        values = self.depth[where].astype(np.float32)
        values[values == 255] = np.nan
        out[inside] = values / 254
        return out

    def region_table(self, parcels: np.ndarray) -> pd.DataFrame:
        """Return the acronym of every level for an array of parcels."""
        rows = self.terms.reindex(parcels)
        return rows.reset_index(drop=True).fillna(OUTSIDE)


def prepare_atlas(
    annotation: Path, laplacian: Path, terms_directory: Path, output: Path
) -> None:
    """Convert the published volumes to memory-mapped half-brain arrays.

    Args:
        annotation: ``annotation_10.nii.gz`` of the 2020 parcellation.
        laplacian: ``laplacian_10.nrrd`` of the 2017 cortical coordinates.
        terms_directory: Folder with the ``parcellation_to_..._*.csv`` tables.
        output: Destination folder.

    Raises:
        ValueError: If the annotation is not mirror-symmetric.
    """
    output.mkdir(parents=True, exist_ok=True)
    middle = round(CCF_MIDLINE_ML_MM / VOXEL_MM)
    full = read_nifti(annotation)
    half = full[:, :, middle:]
    different = float((half != full[:, :, :middle][:, :, ::-1])[::4].mean())
    if different > 0.001:
        raise ValueError(f"Annotation is not symmetric: {different:.2%} differ")
    np.save(output / "parcels_10.npy", np.ascontiguousarray(half.astype(np.uint16)))
    stem = "parcellation_to_parcellation_term_membership"
    tables = {
        kind: pd.read_csv(
            terms_directory / f"{stem}_{kind}.csv", index_col="parcellation_index"
        )
        for kind in ("acronym", "name", "color")
    }
    acronyms = tables["acronym"][list(REGION_LEVELS)].copy()
    acronyms.loc[0] = OUTSIDE
    acronyms.to_parquet(output / "terms_acronym.parquet")
    names = tables["name"][list(REGION_LEVELS)].copy()
    names.loc[0] = "outside the brain"
    names.to_parquet(output / "terms_name.parquet")
    color = tables["color"]
    color.columns = [str(name).removesuffix("_color") for name in color.columns]
    color[list(REGION_LEVELS)].to_parquet(output / "terms_color.parquet")
    isocortex = acronyms.index[acronyms["division"] == "Isocortex"].to_numpy()
    laplace = read_nrrd(laplacian)[:, :, middle:]
    scaled = np.full(half.shape, 255, dtype=np.uint8)
    for start in range(0, len(half), 100):
        part = slice(start, start + 100)
        mask = np.isin(half[part], isocortex)
        values = np.clip(laplace[part], 0, 1) * 254
        scaled[part][mask] = np.round(values[mask]).astype(np.uint8)
    np.save(output / "cortical_depth_10.npy", scaled)
