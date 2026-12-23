"""Pull of manual landmarks on the plane and the warp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.pose import Pose, pose_matrices
from merxen.ccf_registration.warp import WarpGrid, sample_field


@dataclass
class LandmarkTerm:
    """Squared distance between landmarks and their CCF targets.

    Attributes:
        xy_mm: ``(n, 2)`` section points relative to the pose origin.
        targets_mm: ``(n, 3)`` CCF points, on the hemisphere of the pose.
        orientation: Orientation of the pose.
        sigma_mm: Expected landmark accuracy.
        weight: Weight in the combined score.
    """

    xy_mm: torch.Tensor
    targets_mm: torch.Tensor
    orientation: str
    sigma_mm: float = 0.1
    weight: float = 0.5

    @classmethod
    def build(
        cls,
        xy_um: np.ndarray,
        ccf_mm: np.ndarray,
        pose: Pose,
        device: str | torch.device,
    ) -> LandmarkTerm:
        """Place landmarks relative to a pose.

        The true side of a section is unknown, so all targets are mirrored
        together when that brings them closer to the pose.
        """
        found = pose.apply(xy_um)
        mirror = ccf_mm * np.array([1, 1, -1]) + np.array([0, 0, 2 * CCF_MIDLINE_ML_MM])
        direct = np.linalg.norm(found - ccf_mm, axis=1).sum()
        flipped = np.linalg.norm(found - mirror, axis=1).sum()
        targets = ccf_mm if direct <= flipped else mirror
        offsets = (xy_um - pose.origin_um) / 1000.0
        return cls(
            torch.as_tensor(offsets, dtype=torch.float32, device=device),
            torch.as_tensor(targets, dtype=torch.float32, device=device),
            pose.orientation,
        )

    def __call__(
        self, params: torch.Tensor, forward: torch.Tensor, grid: WarpGrid
    ) -> torch.Tensor:
        """Return the (negative) weighted score."""
        moved = self.xy_mm + sample_field(forward, grid, self.xy_mm)
        points = params[0, :3] + moved @ pose_matrices(params, self.orientation)[0].T
        squared = (points - self.targets_mm).square().sum(1) / self.sigma_mm**2
        # Robust: one wrong landmark must not bend the section.
        return -self.weight * torch.log1p(squared / 4).mean()
