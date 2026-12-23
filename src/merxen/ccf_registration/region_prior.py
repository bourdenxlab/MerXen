"""Cell-type probabilities tied to the borders of the CCF annotation.

``density.build_type_volumes`` describes where the reference animals' cells
are, and inherits the registration error of each animal. The volumes built
here instead give every CCF voxel the type composition of its *annotated*
region, so a section fitted to them lines up with the region borders that are
drawn and reported.
"""

from __future__ import annotations

import numpy as np
import torch

from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.density import TypeVolumes, smooth_volume


def region_type_table(
    parcels: np.ndarray,
    type_codes: np.ndarray,
    n_parcels: int,
    n_types: int,
    parent: np.ndarray,
    *,
    parent_weight: float = 50.0,
) -> np.ndarray:
    """Estimate ``P(type | parcel)`` with shrinkage to the parent region.

    Args:
        parcels: Annotation index of each reference cell.
        type_codes: Type of each reference cell; negative codes are ignored.
        n_parcels: Number of annotation indices.
        n_types: Number of types.
        parent: ``(n_parcels,)`` integer label of each parcel's parent region.
        parent_weight: Pseudo-cells drawn from the parent's composition.

    Returns:
        ``(n_parcels, n_types)`` probabilities; rows sum to one.
    """
    keep = (type_codes >= 0) & (parcels >= 0) & (parcels < n_parcels)
    flat = parcels[keep].astype(np.int64) * n_types + type_codes[keep]
    counts = np.bincount(flat, minlength=n_parcels * n_types).astype(np.float64)
    counts = counts.reshape(n_parcels, n_types)
    grouped = np.zeros((int(parent.max()) + 1, n_types))
    np.add.at(grouped, parent, counts)
    overall = counts.sum(0) + 1.0
    overall /= overall.sum()
    grouped = grouped + parent_weight * overall
    grouped /= grouped.sum(1, keepdims=True)
    table = counts + parent_weight * grouped[parent]
    result: np.ndarray = table / table.sum(1, keepdims=True)
    return result


def build_region_volumes(
    annotation: np.ndarray,
    annotation_voxel_mm: float,
    table: np.ndarray,
    template: TypeVolumes,
    *,
    sigma_mm: float = 0.04,
    region_weight: float = 0.7,
) -> TypeVolumes:
    """Combine region compositions with the measured densities.

    The result is the normalised geometric mean
    ``P(t | region) ** w * P(t | position) ** (1 - w)``.

    Args:
        annotation: Annotation volume ``[ap, dv, ml]`` of parcel indices.
        annotation_voxel_mm: Its voxel edge.
        table: ``P(type | parcel)``; row 0 is outside the brain.
        template: Measured densities on the output grid.
        sigma_mm: Smoothing of the region map, which gives the fit a gradient.
        region_weight: Weight ``w`` of the annotation.

    Returns:
        Volumes on the grid of ``template``.
    """
    device = template.prob.device
    factor = round(template.voxel_mm / annotation_voxel_mm)
    shape = template.prob.shape[1:]
    middle = round(CCF_MIDLINE_ML_MM / annotation_voxel_mm)
    half = annotation[:, :, middle : middle + shape[2] * factor].astype(np.int64)
    labels = torch.from_numpy(half).to(device)
    tissue = (labels > 0).float()

    def reduce(volume: torch.Tensor) -> torch.Tensor:
        pooled = torch.nn.functional.avg_pool3d(volume[None, None], factor)
        sigma = sigma_mm / template.voxel_mm
        return smooth_volume(pooled[0, 0], (sigma, sigma, sigma))

    lookup = torch.as_tensor(table, dtype=torch.float32, device=device)
    lookup[0] = 0
    prob = torch.zeros_like(template.prob)
    total = torch.zeros(shape, device=device)
    for code in range(len(template.types)):
        region = reduce(lookup[:, code][labels])
        measured = template.prob[code].float()
        mixed = region.clamp(min=1e-7) ** region_weight
        mixed = mixed * measured.clamp(min=1e-7) ** (1 - region_weight)
        total += mixed
        prob[code] = mixed.half()
    # Partly filled voxels at the surface keep less than full probability, so
    # that cells are pulled inside the brain.
    inside = reduce(tissue)
    for code in range(len(template.types)):
        prob[code] = (prob[code].float() / total * inside).half()
    return TypeVolumes(
        template.types, prob, template.density, template.voxel_mm, template.background
    )
