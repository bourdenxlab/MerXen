"""Smooth, invertible in-plane warp of a section.

The warp is the exponential of a stationary velocity field, so it cannot fold
and its inverse is the exponential of the negated field. It moves section
points inside the section plane before the pose maps them to CCF::

    X = pose( phi(xy) ),    phi = exp(v)

The velocity lives on a coarse control grid and is interpolated with cubic
B-splines; its first and second derivatives are penalised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional

SQUARINGS = 6


@dataclass(frozen=True)
class WarpGrid:
    """Dense grid of the warp in section millimetres (relative to the origin).

    Attributes:
        lower_mm: ``(x, y)`` of the first node.
        spacing_mm: Node distance.
        shape: ``(ny, nx)`` nodes.
        control_every: Dense nodes per control interval.
    """

    lower_mm: tuple[float, float]
    spacing_mm: float
    shape: tuple[int, int]
    control_every: int

    @classmethod
    def around(
        cls,
        xy_mm: np.ndarray,
        *,
        spacing_mm: float = 0.1,
        control_mm: float = 0.5,
        margin_mm: float = 1.0,
    ) -> WarpGrid:
        """Cover a set of points with a margin.

        Args:
            xy_mm: Points to cover.
            spacing_mm: Dense node distance.
            control_mm: Control point distance.
            margin_mm: Extra width on every side.
        """
        every = max(1, round(control_mm / spacing_mm))
        lower = xy_mm.min(0) - margin_mm
        extent = np.ptp(xy_mm, axis=0) + 2 * margin_mm
        intervals = np.ceil(extent / (spacing_mm * every)).astype(int)
        nx, ny = intervals * every + 1
        return cls(
            (float(lower[0]), float(lower[1])), spacing_mm, (int(ny), int(nx)), every
        )

    @property
    def control_shape(self) -> tuple[int, int]:
        """Control nodes ``(ny, nx)`` including the spline border."""
        return (
            (self.shape[0] - 1) // self.control_every + 3,
            (self.shape[1] - 1) // self.control_every + 3,
        )

    def normalise(self, xy_mm: torch.Tensor) -> torch.Tensor:
        """Convert section millimetres to ``grid_sample`` coordinates."""
        lower = torch.tensor(self.lower_mm, device=xy_mm.device, dtype=xy_mm.dtype)
        last = torch.tensor(
            [self.shape[1] - 1, self.shape[0] - 1],
            device=xy_mm.device,
            dtype=xy_mm.dtype,
        )
        return 2 * (xy_mm - lower) / (last * self.spacing_mm) - 1

    def nodes(self, device: torch.device | str) -> torch.Tensor:
        """Return the ``(ny, nx, 2)`` node positions in millimetres."""
        ys = torch.arange(self.shape[0], device=device) * self.spacing_mm
        xs = torch.arange(self.shape[1], device=device) * self.spacing_mm
        grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], -1)
        return grid + torch.tensor(self.lower_mm, device=device)


def _bspline_basis(count: int, every: int, device: torch.device) -> torch.Tensor:
    """Return the ``(count, controls)`` cubic B-spline interpolation matrix."""
    controls = (count - 1) // every + 3
    position = torch.arange(count, device=device, dtype=torch.float32) / every
    cell = position.floor().clamp(max=controls - 4)
    t = position - cell
    weights = torch.stack(
        [
            (1 - t) ** 3 / 6,
            (3 * t**3 - 6 * t**2 + 4) / 6,
            (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6,
            t**3 / 6,
        ],
        1,
    )
    basis = torch.zeros(count, controls, device=device)
    basis.scatter_(1, cell.long()[:, None] + torch.arange(4, device=device), weights)
    return basis


def dense_velocity(control: torch.Tensor, grid: WarpGrid) -> torch.Tensor:
    """Interpolate ``(2, cy, cx)`` control values to the dense grid."""
    rows = _bspline_basis(grid.shape[0], grid.control_every, control.device)
    columns = _bspline_basis(grid.shape[1], grid.control_every, control.device)
    return torch.einsum("yi,cij,xj->cyx", rows, control, columns)


def sample_field(
    field: torch.Tensor, grid: WarpGrid, xy_mm: torch.Tensor
) -> torch.Tensor:
    """Interpolate a ``(2, ny, nx)`` displacement at ``(n, 2)`` points."""
    where = grid.normalise(xy_mm)[None, None]
    out = functional.grid_sample(
        field[None], where, mode="bilinear", padding_mode="border", align_corners=True
    )
    return out[0, :, 0].T


def exponentiate(velocity: torch.Tensor, grid: WarpGrid) -> torch.Tensor:
    """Integrate a dense velocity to a displacement by scaling and squaring."""
    field = velocity / 2**SQUARINGS
    nodes = grid.nodes(velocity.device)
    for _ in range(SQUARINGS):
        moved = nodes + field.permute(1, 2, 0)
        field = (
            field
            + functional.grid_sample(
                field[None],
                grid.normalise(moved)[None],
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0]
        )
    result: torch.Tensor = field
    return result


def roughness(velocity: torch.Tensor, grid: WarpGrid) -> tuple[torch.Tensor, ...]:
    """Return mean squared first (strain) and second (bending, 1/mm) derivatives."""
    step = grid.spacing_mm
    dy, dx = velocity.diff(dim=1) / step, velocity.diff(dim=2) / step
    strain = dy.square().mean() + dx.square().mean()
    bending = (
        (dy.diff(dim=1) / step).square().mean()
        + (dx.diff(dim=2) / step).square().mean()
        + 2 * (dy.diff(dim=2) / step).square().mean()
    )
    return strain, bending


def jacobian_determinant(displacement: torch.Tensor, grid: WarpGrid) -> torch.Tensor:
    """Return the area change of ``phi`` at the interior dense nodes."""
    step = grid.spacing_mm
    dy = (displacement[:, 2:, 1:-1] - displacement[:, :-2, 1:-1]) / (2 * step)
    dx = (displacement[:, 1:-1, 2:] - displacement[:, 1:-1, :-2]) / (2 * step)
    return (1 + dx[0]) * (1 + dy[1]) - dx[1] * dy[0]
