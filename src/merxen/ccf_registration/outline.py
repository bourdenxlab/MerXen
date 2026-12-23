"""Agreement of the atlas brain surface with the tissue outline.

Cell types say nothing about empty glass, so without this term the atlas may
extend past the real surface at no cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from scipy import ndimage

from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.pose import Pose, pose_matrices
from merxen.ccf_registration.tissue import TissueMask
from merxen.ccf_registration.warp import WarpGrid, sample_field


@dataclass
class OutlineTerm:
    """Penalty for atlas brain on empty glass and tissue outside the atlas.

    Attributes:
        tissue: ``(n,)`` 1 for tissue pixels, 0 for empty ones.
        xy_mm: ``(n, 2)`` pixel centres relative to the pose origin.
        brain: ``[ap, dv, |ml|]`` fraction of each voxel inside the brain.
        voxel_mm: Voxel edge of ``brain``.
        orientation: Orientation of the pose.
        area: Number of tissue pixels, the unit of the penalty.
        side: +1 or -1 for a hemisection on that side of the midline, else 0.
        weight: Weight in the combined score.
    """

    tissue: torch.Tensor
    xy_mm: torch.Tensor
    brain: torch.Tensor
    voxel_mm: float
    orientation: str
    area: float
    side: int
    weight: float = 3.0

    @classmethod
    def build(
        cls,
        mask: TissueMask,
        pose: Pose,
        brain: torch.Tensor,
        voxel_mm: float,
        *,
        weight: float = 3.0,
        band_um: float = 600.0,
        hemisection_share: float = 0.88,
    ) -> OutlineTerm:
        """Select the informative pixels of a section.

        Only pixels within ``band_um`` of the tissue surface count, on either
        side. Missing or foreign tissue beyond that cannot be explained by a
        small deformation and must not pull on the fit.

        Args:
            mask: Tissue outline.
            pose: Start pose.
            brain: Half-brain inside fraction.
            voxel_mm: Its voxel edge.
            weight: Weight in the combined score.
            band_um: Half-width of the band.
            hemisection_share: Share of tissue on one side of the midline from
                which a section counts as a hemisection.
        """
        reach = band_um / mask.pixel_um
        distance = ndimage.distance_transform_edt(~mask.tissue)
        depth = ndimage.distance_transform_edt(mask.tissue)
        centres = mask.centres_um()
        use = mask.scanned & (distance <= reach) & (depth <= reach)
        lateral = pose.apply(centres[mask.tissue])[:, 2] - CCF_MIDLINE_ML_MM
        share = float((lateral > 0).mean())
        side = 0
        if pose.orientation == "coronal":
            side = int(share >= hemisection_share) - int(share <= 1 - hemisection_share)
        device = brain.device
        offsets = (centres[use] - pose.origin_um) / 1000.0
        return cls(
            torch.as_tensor(mask.tissue[use], dtype=torch.float32, device=device),
            torch.as_tensor(offsets, dtype=torch.float32, device=device),
            brain,
            voxel_mm,
            pose.orientation,
            float(mask.tissue.sum()),
            side,
            weight,
        )

    def mismatch(
        self, params: torch.Tensor, forward: torch.Tensor, grid: WarpGrid
    ) -> torch.Tensor:
        """Return the mismatched area as a fraction of the tissue area."""
        moved = self.xy_mm + sample_field(forward, grid, self.xy_mm)
        matrix = pose_matrices(params, self.orientation)[0]
        points = params[0, :3] + moved @ matrix.T
        lateral = points[:, 2] - CCF_MIDLINE_ML_MM
        # The first voxel beyond the midline is its own mirror image; without the
        # limit it would be blended with the empty padding.
        distance = lateral.abs().clamp(min=self.voxel_mm / 2)
        folded = torch.stack([distance, points[:, 1], points[:, 0]], -1)
        size = torch.tensor(self.brain.shape[::-1], device=points.device)
        where = (2 * folded / (size * self.voxel_mm) - 1).view(1, 1, 1, -1, 3)
        inside = functional.grid_sample(
            self.brain[None, None], where, padding_mode="zeros", align_corners=False
        ).view(-1)
        difference = (inside - self.tissue).abs()
        if self.side:
            # The other hemisphere was cut away; it is not missing tissue.
            other = (lateral.detach() * self.side < 0.1) & (self.tissue == 0)
            difference = difference * ~other
        return difference.sum() / self.area

    def __call__(
        self, params: torch.Tensor, forward: torch.Tensor, grid: WarpGrid
    ) -> torch.Tensor:
        """Return the (negative) weighted score."""
        return -self.weight * self.mismatch(params, forward, grid)


def brain_fraction(
    annotation: np.ndarray, voxel_mm: float, *, device: str | torch.device = "cuda"
) -> tuple[torch.Tensor, float]:
    """Return the half-brain inside fraction at twice the voxel edge.

    Args:
        annotation: Full ``[ap, dv, ml]`` annotation, 0 outside the brain.
        voxel_mm: Its voxel edge.
        device: Torch device.

    Returns:
        The volume and its voxel edge.
    """
    middle = round(CCF_MIDLINE_ML_MM / voxel_mm)
    half = torch.from_numpy(np.asarray(annotation[:, :, middle:]) > 0)
    pooled = functional.avg_pool3d(half.to(device).float()[None, None], 2)
    return pooled[0, 0], 2 * voxel_mm
