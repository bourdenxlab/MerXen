"""Cell-type probability volumes in CCF space.

``P(type | position)`` is estimated from reference cells with known CCF
coordinates (ABC atlas MERFISH animals). Because the CCF is mirror-symmetric,
cells of both hemispheres are pooled in one half volume indexed by the
distance from the midline.

Counts are smoothed at a fine and a coarse scale: the fine one keeps cortical
layers and nuclei, the coarse one fills the gaps between reference sections.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM, CCF_SHAPE_MM


@dataclass
class TypeVolumes:
    """Cell-type probabilities on a half-brain CCF grid.

    Attributes:
        types: Type names, the order of the first axis of ``prob``.
        prob: ``P(type | voxel)``, shape ``(type, ap, dv, |ml|)``.
        density: Smoothed cell density relative to its brain-wide median.
        voxel_mm: Voxel edge in millimetres.
        background: Brain-wide type frequencies.
    """

    types: list[str]
    prob: torch.Tensor
    density: torch.Tensor
    voxel_mm: float
    background: torch.Tensor


def _gaussian_kernel(sigma_voxels: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(np.ceil(3 * sigma_voxels)))
    offsets = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (offsets / sigma_voxels) ** 2)
    return kernel / kernel.sum()


def smooth_volume(volume: torch.Tensor, sigma_voxels: Sequence[float]) -> torch.Tensor:
    """Gaussian-smooth a half-brain volume, mirrored at the midline.

    Args:
        volume: Tensor ``(ap, dv, |ml|)`` whose last axis starts at the midline.
        sigma_voxels: Standard deviation per axis in voxels.

    Returns:
        The smoothed volume, same shape.
    """
    out = volume[None, None]
    padding: tuple[int, ...]
    for axis, sigma in enumerate(sigma_voxels):
        kernel = _gaussian_kernel(float(sigma), volume.device)
        radius = (len(kernel) - 1) // 2
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = len(kernel)
        if axis == 2:
            mirrored = out[..., :radius].flip(-1)
            out = functional.pad(torch.cat([mirrored, out], dim=-1), (0, radius))
            padding = (0, 0, 0)
        else:
            padding = tuple(radius if i == axis else 0 for i in range(3))
        out = functional.conv3d(out, kernel.view(shape), padding=padding)
    return out[0, 0]


def build_type_volumes(
    ccf_mm: np.ndarray,
    type_codes: np.ndarray,
    types: Sequence[str],
    *,
    animal_codes: np.ndarray | None = None,
    voxel_mm: float = 0.05,
    fine_sigma_mm: tuple[float, float, float] = (0.10, 0.06, 0.06),
    coarse_sigma_mm: float = 0.25,
    coarse_weight: float = 0.03,
    device: str | torch.device = "cuda",
) -> TypeVolumes:
    """Estimate ``P(type | position)`` from reference cells.

    Args:
        ccf_mm: ``(n, 3)`` CCF points (ap, dv, ml) in millimetres.
        type_codes: Integer type of each cell; negative codes are ignored.
        types: Type names the codes index.
        animal_codes: Animal of each cell. Each animal is scaled to the same
            total weight so that a densely sampled one does not dominate.
        voxel_mm: Voxel edge in millimetres.
        fine_sigma_mm: Fine smoothing (ap, dv, ml); wider along AP because
            coronal reference sections are 0.1-0.2 mm apart.
        coarse_sigma_mm: Coarse smoothing that fills unsampled positions.
        coarse_weight: Weight of the coarse estimate.
        device: Torch device.

    Returns:
        The probability volumes.
    """
    device = torch.device(device)
    shape = (
        round(CCF_SHAPE_MM[0] / voxel_mm),
        round(CCF_SHAPE_MM[1] / voxel_mm),
        round(CCF_MIDLINE_ML_MM / voxel_mm),
    )
    points = np.column_stack(
        [ccf_mm[:, 0], ccf_mm[:, 1], np.abs(ccf_mm[:, 2] - CCF_MIDLINE_ML_MM)]
    )
    index = np.floor(points / voxel_mm).astype(np.int64)
    inside = ((index >= 0) & (index < np.array(shape))).all(axis=1)
    keep = inside & (type_codes >= 0)
    index, codes = index[keep], np.asarray(type_codes)[keep].astype(np.int64)
    weight = np.ones(len(codes), dtype=np.float32)
    if animal_codes is not None:
        animals = np.asarray(animal_codes)[keep]
        for animal in np.unique(animals):
            chosen = animals == animal
            weight[chosen] = len(codes) / (len(np.unique(animals)) * chosen.sum())
    flat = np.ravel_multi_index(tuple(index.T), shape)
    order = np.argsort(codes, kind="stable")
    flat_t = torch.from_numpy(flat[order]).to(device)
    weight_t = torch.from_numpy(weight[order]).to(device)
    bounds = np.searchsorted(codes[order], np.arange(len(types) + 1))
    fine = [sigma / voxel_mm for sigma in fine_sigma_mm]
    coarse = [coarse_sigma_mm / voxel_mm] * 3

    size = int(np.prod(shape))
    prob = torch.zeros((len(types), *shape), dtype=torch.float16, device=device)
    total = torch.zeros(shape, device=device)
    raw: list[torch.Tensor] = []
    # Two passes keep only half-precision volumes in memory: the first sums
    # the density, the second normalises each type by it.
    for code in range(len(types)):
        start, stop = bounds[code], bounds[code + 1]
        counts = torch.zeros(size, device=device)
        if stop > start:
            counts.index_add_(0, flat_t[start:stop], weight_t[start:stop])
        volume = counts.view(shape)
        blurred = smooth_volume(volume, fine)
        blurred = blurred + coarse_weight * smooth_volume(volume, coarse)
        total += blurred
        prob[code] = blurred.half()
        raw.append(blurred.sum())
    floor = 1e-3
    for code in range(len(types)):
        prob[code] = (prob[code].float() / (total + floor)).half()
    background = torch.stack(raw)
    background = background / background.sum()
    occupied = total[total > 0.05 * total.max()]
    density = total / occupied.median()
    return TypeVolumes(list(types), prob, density, voxel_mm, background)
