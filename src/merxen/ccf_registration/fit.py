"""Joint refinement of the plane and the in-plane warp."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch

from merxen.ccf_registration.density import TypeVolumes
from merxen.ccf_registration.pose import (
    OUTLIER_FRACTION,
    Pose,
    PoseScorer,
    SectionCells,
    _penalty,
    into_window,
    lookup,
    pose_matrices,
)
from merxen.ccf_registration.warp import (
    WarpGrid,
    dense_velocity,
    exponentiate,
    roughness,
    sample_field,
)

# (params (1, 9), forward displacement, grid) -> scalar score to maximise.
ImageTerm = Callable[[torch.Tensor, torch.Tensor, WarpGrid], torch.Tensor]


@dataclass(frozen=True)
class SectionFit:
    """Plane plus warp of one section.

    Attributes:
        pose: Refined plane.
        grid: Grid of the displacement fields.
        forward: ``(2, ny, nx)`` displacement ``phi(xy) - xy`` in millimetres.
        inverse: Displacement of the inverse warp on the same grid.
        score: Mean log-likelihood ratio after the warp.
    """

    pose: Pose
    grid: WarpGrid
    forward: np.ndarray
    inverse: np.ndarray
    score: float


def fit_warp(
    volumes: TypeVolumes,
    cells: SectionCells,
    pose: Pose,
    *,
    steps: int = 250,
    sample: int = 40000,
    strain_weight: float = 0.3,
    bending_weight: float = 0.01,
    scale_center: float = 1.05,
    control_mm: float = 0.5,
    image_term: ImageTerm | None = None,
    window_mm: tuple[float, float] | None = None,
    seed: int = 0,
) -> SectionFit:
    """Refine a pose together with a smooth in-plane warp.

    Args:
        volumes: Fine reference volumes.
        cells: Section cells.
        pose: Start pose from the plane search.
        steps: Optimiser steps.
        sample: Cells drawn.
        strain_weight: Penalty on the first derivative of the velocity.
        bending_weight: Penalty on the second derivative.
        scale_center: Expected CCF size over section size.
        control_mm: Control point distance.
        image_term: Optional image similarity added to the score.
        window_mm: Range the plane position must stay in, as in ``search_pose``.
        seed: Seed of the cell sample.

    Returns:
        The refined plane and warp.
    """
    device = volumes.prob.device
    scorer = PoseScorer(volumes, cells, sample=sample, seed=seed)
    grid = WarpGrid.around(cells.xy_mm, control_mm=control_mm)
    start = torch.as_tensor(pose.params, dtype=torch.float32, device=device)[None]
    unit = torch.tensor(
        [0.1, 0.1, 0.1, 0.03, 0.03, 0.03, 0.02, 0.02, 0.01], device=device
    )
    start = into_window(start, pose.orientation, window_mm)
    delta = torch.zeros_like(start, requires_grad=True)
    control = torch.zeros((2, *grid.control_shape), device=device, requires_grad=True)
    optimiser = torch.optim.Adam(
        [{"params": [delta], "lr": 0.1}, {"params": [control], "lr": 0.02}]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)

    def evaluate() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        params = start + delta * unit
        velocity = dense_velocity(control, grid)
        forward = exponentiate(velocity, grid)
        moved = scorer.xy + sample_field(forward, grid, scorer.xy)
        matrix = pose_matrices(params, pose.orientation)
        points = params[:, None, :3] + torch.einsum("pik,nk->pni", matrix, moved)
        prob = lookup(volumes, points, scorer.codes, linear=True)
        ratio = (1 - OUTLIER_FRACTION) * prob / scorer.prior + OUTLIER_FRACTION
        return params, velocity, forward, ratio.log().mean()

    for _ in range(steps):
        optimiser.zero_grad()
        params, velocity, forward, score = evaluate()
        strain, bending = roughness(velocity, grid)
        # The mean displacement belongs to the pose, not to the warp.
        drift = velocity.mean(dim=(1, 2)).square().sum()
        loss = (
            -score
            + strain_weight * strain
            + bending_weight * bending
            + drift
            + _penalty(params, scale_center).sum()
        )
        if image_term is not None:
            loss = loss - image_term(params, forward, grid)
        loss.backward()
        optimiser.step()
        schedule.step()
        if window_mm is not None:
            # Projected and not penalised: Adam rebounds from a steep penalty,
            # which hides that the cells pull the plane out of the window.
            with torch.no_grad():
                inside = into_window(start + delta * unit, pose.orientation, window_mm)
                delta.copy_((inside - start) / unit)
    with torch.no_grad():
        params, velocity, forward, score = evaluate()
        inverse = exponentiate(-velocity, grid)
    refined = replace(pose, params=params[0].double().cpu().numpy(), score=float(score))
    return SectionFit(
        refined, grid, forward.cpu().numpy(), inverse.cpu().numpy(), float(score)
    )


def section_to_ccf(fit: SectionFit, xy_um: np.ndarray) -> np.ndarray:
    """Map section microns to CCF millimetres ``(ap, dv, ml)``."""
    offsets = (np.asarray(xy_um, dtype=np.float64) - fit.pose.origin_um) / 1000.0
    moved = offsets + _interpolate(fit.forward, fit.grid, offsets)
    points: np.ndarray = fit.pose.params[:3] + moved @ fit.pose.matrix().T
    return points


def ccf_to_section(
    fit: SectionFit, ccf_mm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map CCF points to the section.

    Args:
        fit: Section fit.
        ccf_mm: ``(n, 3)`` CCF millimetres.

    Returns:
        Section microns of the nearest point on the plane, and the signed
        distance of each point from the plane in microns.
    """
    matrix = fit.pose.matrix()
    shift = np.asarray(ccf_mm, dtype=np.float64) - fit.pose.params[:3]
    off_plane = shift @ fit.pose.normal() * 1000.0
    flat = shift @ np.linalg.pinv(matrix).T
    offsets = flat + _interpolate(fit.inverse, fit.grid, flat)
    return offsets * 1000.0 + fit.pose.origin_um, off_plane


def _interpolate(field: np.ndarray, grid: WarpGrid, xy_mm: np.ndarray) -> np.ndarray:
    """Bilinear, border-clamped interpolation with bounded memory."""
    position = (xy_mm - np.array(grid.lower_mm)) / grid.spacing_mm
    last = np.array([grid.shape[1] - 1, grid.shape[0] - 1])
    position = np.clip(position, 0, last)
    corner = np.minimum(position.astype(np.int64), last - 1)
    frac = position - corner
    components: list[np.ndarray] = list(field.astype(np.float64))
    x, y = corner[:, 0], corner[:, 1]
    fx, fy = frac[:, 0], frac[:, 1]
    return np.stack(
        [
            (1 - fy) * ((1 - fx) * f[y, x] + fx * f[y, x + 1])
            + fy * ((1 - fx) * f[y + 1, x] + fx * f[y + 1, x + 1])
            for f in components
        ],
        1,
    )
