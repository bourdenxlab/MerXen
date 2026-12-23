"""Settings of the CCF registration stage.

They live here and not in ``merxen.config`` because the content of that file is
part of the task hash of the map-first hierarchy step
(``HIERARCHY_SOURCES`` in ``workflows/lib/AnnotationReferences.groovy``): an
edit there re-runs clustering for every map-first row on ``-resume``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class CcfRegistrationConfig(BaseModel):
    """Configuration for the Allen CCFv3 registration of one mouse section."""

    dataset_name: str
    platform: Literal["MERSCOPE", "XENIUM"]
    latest_zarr_path: Path
    output_dir: Path
    reference_dir: Path
    # Tables with cell-type labels, in order of preference; the first one that
    # exists drives the registration. Empty: every clustered table is tried.
    label_table_keys: list[str] = Field(default_factory=list)
    subclass_column: str = "ct_subclass_name"
    # Micron-to-pixel source of the nuclear image; without one that resolves,
    # the registration uses the cell types and the tissue outline only.
    original_data_path: Path | None = None
    transform_path: Path | None = None
    nuclear_channel: str = "DAPI"
    orientation: Literal["auto", "coronal", "sagittal"] = "auto"
    hints_path: Path | None = None
    # Leave folds, damage, debris and pieces of other sections without a
    # region and without a cortical depth.
    flag_artifacts: bool = True
    image_weight: float = Field(default=0.3, ge=0.0)
    outline_weight: float = Field(default=2.0, ge=0.0)
    strain_weight: float = Field(default=5.0, gt=0.0)
    bending_weight: float = Field(default=0.2, ge=0.0)
    write_spatialdata: bool = True
    annotate_transcripts: bool = True
    points_key: str = "transcripts"
    device: str = "cuda"
    n_jobs: int = Field(default=4, ge=1)
    seed: int = 0
