"""Similarity of the nuclear image with the CCF-aligned Nissl volume.

DAPI and Nissl both show where cells are packed, but with unrelated
brightness, so they are compared by local normalised cross-correlation: only
the pattern inside each window counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.pose import pose_matrices
from merxen.ccf_registration.warp import WarpGrid, sample_field


@dataclass
class NisslVolume:
    """Half-brain Nissl volume, last axis = distance from the midline."""

    values: torch.Tensor
    voxel_mm: float

    @classmethod
    def from_array(
        cls, nissl: np.ndarray, voxel_mm: float, device: str | torch.device = "cuda"
    ) -> NisslVolume:
        """Average the two hemispheres of a full ``[ap, dv, ml]`` volume.

        Args:
            nissl: Full volume on the CCF grid.
            voxel_mm: Its voxel edge.
            device: Torch device.
        """
        middle = round(CCF_MIDLINE_ML_MM / voxel_mm)
        volume = torch.from_numpy(np.asarray(nissl, dtype=np.float32)).to(device)
        right = volume[:, :, middle : 2 * middle]
        left = volume[:, :, :middle].flip(2)
        values = (right + left) / 2
        scale = torch.quantile(values[values > 0][::97], 0.99)
        return cls((values / scale).clamp(0, 1.5), voxel_mm)

    def sample(self, points: torch.Tensor) -> torch.Tensor:
        """Trilinearly sample ``(..., 3)`` CCF millimetres, 0 outside."""
        # The first voxel beyond the midline is its own mirror image; without the
        # limit it would be blended with the empty padding.
        lateral = (points[..., 2] - CCF_MIDLINE_ML_MM).abs()
        lateral = lateral.clamp(min=self.voxel_mm / 2)
        folded = torch.stack([lateral, points[..., 1], points[..., 0]], -1)
        size = torch.tensor(self.values.shape[::-1], device=points.device)
        where = 2 * folded / (size * self.voxel_mm) - 1
        flat = where.reshape(1, 1, 1, -1, 3)
        out = functional.grid_sample(
            self.values[None, None], flat, padding_mode="zeros", align_corners=False
        )
        return out.view(points.shape[:-1])


@dataclass
class ImageTerm:
    """Weighted local correlation between a section image and the Nissl volume.

    Attributes:
        image: ``(ny, nx)`` nuclear image scaled to about 0-1.
        mask: ``(ny, nx)`` pixels to use (tissue without debris).
        xy_mm: ``(ny, nx, 2)`` pixel centres relative to the pose origin.
        nissl: Reference volume.
        orientation: Orientation of the pose.
        weight: Weight in the combined score.
        window: Correlation window in pixels (odd).
    """

    image: torch.Tensor
    mask: torch.Tensor
    xy_mm: torch.Tensor
    nissl: NisslVolume
    orientation: str
    weight: float = 0.5
    window: int = 13

    def correlation(
        self, params: torch.Tensor, forward: torch.Tensor, grid: WarpGrid
    ) -> torch.Tensor:
        """Return the local correlation of every pixel."""
        flat = self.xy_mm.reshape(-1, 2)
        moved = flat + sample_field(forward, grid, flat)
        matrix = pose_matrices(params, self.orientation)[0]
        points = params[0, :3] + moved @ matrix.T
        atlas = self.nissl.sample(points).view(self.image.shape)
        return local_correlation(self.image, atlas, self.mask, self.window)

    def __call__(
        self, params: torch.Tensor, forward: torch.Tensor, grid: WarpGrid
    ) -> torch.Tensor:
        """Return the weighted mean correlation over the mask."""
        values = self.correlation(params, forward, grid)
        return self.weight * (values * self.mask).sum() / self.mask.sum()


def local_correlation(
    first: torch.Tensor, second: torch.Tensor, mask: torch.Tensor, window: int
) -> torch.Tensor:
    """Masked normalised cross-correlation in a square window.

    Args:
        first: ``(ny, nx)`` image.
        second: Image of the same shape.
        mask: Weights, 0 for pixels to ignore.
        window: Window edge in pixels (odd).

    Returns:
        ``(ny, nx)`` correlations in ``[-1, 1]``.
    """
    pad = window // 2

    def mean(values: torch.Tensor) -> torch.Tensor:
        return functional.avg_pool2d(values[None, None], window, 1, pad)[0, 0]

    weight = mean(mask).clamp(min=1e-3)
    mean_a, mean_b = mean(first * mask) / weight, mean(second * mask) / weight
    var_a = mean(first.square() * mask) / weight - mean_a.square()
    var_b = mean(second.square() * mask) / weight - mean_b.square()
    cov = mean(first * second * mask) / weight - mean_a * mean_b
    return cov / ((var_a.clamp(min=0) + 1e-4) * (var_b.clamp(min=0) + 1e-4)).sqrt()
