"""Plane search: position, three angles, scales and shear of a section.

A pose maps section points to CCF::

    p  = S(sx, sy, shear) . Rz(in_plane) . (xy - origin)
    X  = center + B . Ry(tilt_x) . Rx(tilt_y) . (p, 0)

``B`` is the base frame (coronal, sagittal or mirrored sagittal), so all use
the same code.

The score of a pose is the mean log-likelihood ratio of the cells' types at
their mapped CCF positions against the section's own type frequencies, with an
outlier floor so that wrong labels, damage or debris cannot dominate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch

from merxen.ccf_registration.conventions import (
    BASE_FRAMES,
    CCF_MIDLINE_ML_MM,
    ORIENTATION_FRAMES,
)
from merxen.ccf_registration.density import TypeVolumes

# Order of the optimised parameter vector.
PARAMETERS = (
    "ap",
    "dv",
    "ml",
    "in_plane",
    "tilt_x",
    "tilt_y",
    "log_sx",
    "log_sy",
    "shear",
)
OUTLIER_FRACTION = 0.05
MAX_TILT_RAD = 0.35


@dataclass(frozen=True)
class SectionCells:
    """Cells of one section prepared for scoring.

    Attributes:
        xy_mm: ``(n, 2)`` positions in millimetres relative to ``origin_um``.
        codes: Type code of each cell in the reference's type list.
        origin_um: Section point (microns) that maps to the pose centre.
    """

    xy_mm: np.ndarray
    codes: np.ndarray
    origin_um: np.ndarray


def area_centroid(xy_um: np.ndarray, bin_um: float = 200.0) -> np.ndarray:
    """Return the centroid of the tissue area, whatever the cell density.

    Args:
        xy_um: Cell positions in microns.
        bin_um: Edge of the occupancy bins.

    Returns:
        ``(x, y)`` in microns.
    """
    bins, counts = np.unique(
        np.floor(np.asarray(xy_um) / bin_um).astype(np.int64),
        axis=0,
        return_counts=True,
    )
    tissue = bins[counts >= max(2, 0.05 * np.median(counts))]
    centre: np.ndarray = (tissue.mean(0) + 0.5) * bin_um
    return centre


@dataclass(frozen=True)
class Pose:
    """One section plane in CCF.

    Attributes:
        orientation: Key of ``BASE_FRAMES``.
        params: Values in the order of ``PARAMETERS`` (mm, radians, log scale).
        origin_um: Section point (microns) that maps to the centre.
        score: Mean log-likelihood ratio per cell.
    """

    orientation: str
    params: np.ndarray
    origin_um: np.ndarray
    score: float

    def matrix(self) -> np.ndarray:
        """Return the ``(3, 2)`` matrix from section mm offsets to CCF mm."""
        params = torch.as_tensor(self.params, dtype=torch.float64)[None]
        return pose_matrices(params, self.orientation)[0].numpy()

    def apply(self, xy_um: np.ndarray) -> np.ndarray:
        """Map section microns to CCF millimetres ``(ap, dv, ml)``."""
        offsets = (np.asarray(xy_um, dtype=np.float64) - self.origin_um) / 1000.0
        points: np.ndarray = self.params[:3] + offsets @ self.matrix().T
        return points

    def normal(self) -> np.ndarray:
        """Return the unit normal of the plane in CCF axes."""
        matrix = self.matrix()
        normal = np.cross(matrix[:, 0], matrix[:, 1])
        unit: np.ndarray = normal / np.linalg.norm(normal)
        return unit


def pose_matrices(params: torch.Tensor, orientation: str) -> torch.Tensor:
    """Return the ``(p, 3, 2)`` linear parts of a batch of poses.

    Args:
        params: ``(p, 9)`` parameters in the order of ``PARAMETERS``.
        orientation: Key of ``BASE_FRAMES``.
    """
    theta, tilt_x, tilt_y = params[:, 3], params[:, 4], params[:, 5]
    scale_x, scale_y, shear = params[:, 6].exp(), params[:, 7].exp(), params[:, 8]
    cos, sin = torch.cos(theta), torch.sin(theta)
    # First two rows of S . Rz.
    row_x = torch.stack([scale_x * cos + shear * sin, -scale_x * sin + shear * cos], -1)
    row_y = torch.stack([scale_y * sin, scale_y * cos], -1)
    cx, sx, cy, sy = tilt_x.cos(), tilt_x.sin(), tilt_y.cos(), tilt_y.sin()
    zero = torch.zeros_like(cx)
    # Columns of Ry(tilt_x) . Rx(tilt_y) for the two in-plane axes.
    axis_x = torch.stack([cx, zero, -sx], -1)
    axis_y = torch.stack([sx * sy, cy, cx * sy], -1)
    local = axis_x[:, :, None] * row_x[:, None, :] + axis_y[:, :, None] * row_y[:, None]
    base = torch.as_tensor(
        BASE_FRAMES[orientation], dtype=params.dtype, device=params.device
    )
    return torch.einsum("ij,pjk->pik", base, local)


def lookup(
    volumes: TypeVolumes, points: torch.Tensor, codes: torch.Tensor, *, linear: bool
) -> torch.Tensor:
    """Return ``P(type_i | point_i)`` for batches of CCF points.

    Args:
        volumes: Reference probabilities.
        points: ``(p, n, 3)`` CCF millimetres.
        codes: ``(n,)`` type codes.
        linear: Trilinear (differentiable) instead of nearest lookup.

    Returns:
        ``(p, n)`` probabilities, 0 outside the volume.
    """
    shape = volumes.prob.shape[1:]
    voxels = shape[0] * shape[1] * shape[2]
    flat = volumes.prob.view(-1)
    folded = torch.stack(
        [
            points[..., 0],
            points[..., 1],
            (points[..., 2] - CCF_MIDLINE_ML_MM).abs(),
        ],
        -1,
    )
    grid = folded / volumes.voxel_mm
    limit = torch.tensor(shape, device=points.device)
    base = codes[None].long() * voxels

    def fetch(index: torch.Tensor) -> torch.Tensor:
        inside = ((index[..., :2] >= 0) & (index < limit)[..., :2]).all(-1)
        inside &= index[..., 2] < limit[2]
        # The first voxel beyond the midline is its own mirror image.
        index = torch.minimum(index.clamp(min=0), limit - 1)
        voxel = (index[..., 0] * shape[1] + index[..., 1]) * shape[2] + index[..., 2]
        return flat[base + voxel].float() * inside

    if not linear:
        return fetch(grid.floor().long())
    position = grid - 0.5
    corner = position.detach().floor()
    frac = position - corner
    corner = corner.long()
    # Only the weights carry a gradient; the eight corners are fetched once.
    with torch.no_grad():
        bits = torch.tensor(
            [[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)],
            device=points.device,
        )
        value = fetch(corner[None] + bits[:, None, None])
    ap, dv, ml = frac.unbind(-1)
    value = torch.lerp(value[0::2], value[1::2], ml)
    value = torch.lerp(value[0::2], value[1::2], dv)
    return torch.lerp(value[0], value[1], ap)


class PoseScorer:
    """Scores batches of poses for a fixed sample of cells."""

    def __init__(
        self,
        volumes: TypeVolumes,
        cells: SectionCells,
        *,
        sample: int,
        seed: int = 0,
    ) -> None:
        """Draw the cell sample.

        Args:
            volumes: Reference probabilities.
            cells: Section cells.
            sample: Number of cells drawn; rare types are drawn more often.
            seed: Sampling seed.
        """
        self.volumes = volumes
        device = volumes.prob.device
        frequency = np.bincount(cells.codes, minlength=len(volumes.types)).astype(float)
        weight = 1.0 / np.sqrt(frequency[cells.codes])
        rng = np.random.default_rng(seed)
        size = min(sample, len(cells.codes))
        chosen = rng.choice(
            len(weight), size=size, replace=False, p=weight / weight.sum()
        )
        self.xy = torch.as_tensor(cells.xy_mm[chosen], dtype=torch.float32).to(device)
        self.codes = torch.as_tensor(cells.codes[chosen]).to(device)
        drawn = np.bincount(cells.codes[chosen], minlength=len(volumes.types)) + 0.5
        prior = torch.as_tensor(drawn / drawn.sum(), dtype=torch.float32).to(device)
        # Tempered towards uniform so that abundant types keep some weight.
        self.prior = prior[self.codes].clamp(min=1e-4)

    def points(self, params: torch.Tensor, orientation: str) -> torch.Tensor:
        """Map the sampled cells to CCF for a batch of poses."""
        matrix = pose_matrices(params, orientation)
        return params[:, None, :3] + torch.einsum("pik,nk->pni", matrix, self.xy)

    def score(
        self, params: torch.Tensor, orientation: str, *, linear: bool
    ) -> torch.Tensor:
        """Return the mean log-likelihood ratio of each pose."""
        prob = lookup(
            self.volumes, self.points(params, orientation), self.codes, linear=linear
        )
        ratio = (1 - OUTLIER_FRACTION) * prob / self.prior + OUTLIER_FRACTION
        return ratio.log().mean(-1)


def _penalty(params: torch.Tensor, scale_center: float) -> torch.Tensor:
    """Priors: plausible scale and stretch, small shear, limited tilt.

    A plane more than ``MAX_TILT_RAD`` off its orientation is refused, so that
    a coronal start cannot turn into a sagittal plane or the reverse.
    """
    log_center = float(np.log(scale_center))
    mean_scale = (params[:, 6] + params[:, 7]) / 2 - log_center
    tilt = params[:, 4:6].square().sum(1).add(1e-12).sqrt()
    return (
        0.01 * (mean_scale / 0.12) ** 2
        + 0.01 * ((params[:, 6] - params[:, 7]) / 0.15) ** 2
        + 0.01 * (params[:, 8] / 0.05) ** 2
        + 0.01 * (tilt / 0.15) ** 2
        + 50 * (tilt - MAX_TILT_RAD).clamp(min=0) ** 2
    )


def _refine(
    scorer: PoseScorer,
    start: torch.Tensor,
    orientation: str,
    *,
    steps: int,
    scale_center: float,
    rate: float,
    window_mm: tuple[float, float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Maximise the penalised score of a batch of starts with Adam."""
    # Units that make one step comparable across mm, radians and log scale.
    unit = torch.tensor(
        [0.1, 0.1, 0.1, 0.03, 0.03, 0.03, 0.02, 0.02, 0.01], device=start.device
    )
    delta = torch.zeros_like(start, requires_grad=True)
    optimiser = torch.optim.Adam([delta], lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    for _ in range(steps):
        optimiser.zero_grad()
        params = start + delta * unit
        loss = (
            _penalty(params, scale_center)
            + _outside_window(params, orientation, window_mm)
            - scorer.score(params, orientation, linear=True)
        )
        loss.sum().backward()
        optimiser.step()
        schedule.step()
    with torch.no_grad():
        params = start + delta * unit
        value = scorer.score(params, orientation, linear=True)
        value = value - _outside_window(params, orientation, window_mm)
        return params, value - _penalty(params, scale_center)


def plane_position(params: torch.Tensor, orientation: str) -> torch.Tensor:
    """Return the CCF position along the cutting axis of a batch of poses.

    Args:
        params: ``(p, 9)`` parameters in the order of ``PARAMETERS``.
        orientation: Key of ``BASE_FRAMES``.

    Returns:
        ``(p,)`` millimetres: AP for coronal planes, ML for sagittal ones. The
        halves are equivalent, so ML is given on the lower one.
    """
    if orientation == "coronal":
        return params[:, 0]
    return CCF_MIDLINE_ML_MM - (params[:, 2] - CCF_MIDLINE_ML_MM).abs()


def into_window(
    params: torch.Tensor, orientation: str, window_mm: tuple[float, float] | None
) -> torch.Tensor:
    """Move planes outside the wanted range to its nearest limit.

    Args:
        params: ``(p, 9)`` parameters in the order of ``PARAMETERS``.
        orientation: Key of ``BASE_FRAMES``.
        window_mm: Range in the convention of ``plane_position``, or ``None``.

    Returns:
        The parameters; a sagittal plane stays on its side of the midline.
    """
    if window_mm is None:
        return params
    position = plane_position(params, orientation)
    shift = position.clamp(*window_mm) - position
    moved = params.clone()
    if orientation == "coronal":
        moved[:, 0] += shift
    else:
        upper = params[:, 2] > CCF_MIDLINE_ML_MM
        moved[:, 2] += torch.where(upper, -shift, shift)
    return moved


def _outside_window(
    params: torch.Tensor, orientation: str, window_mm: tuple[float, float] | None
) -> torch.Tensor:
    """Penalise planes outside the wanted range, else refinement leaves it."""
    if window_mm is None:
        return torch.zeros(len(params), device=params.device)
    position = plane_position(params, orientation)
    low, high = window_mm
    return 20 * ((low - position).clamp(min=0) + (position - high).clamp(min=0))


def _slab_centres(
    volumes: TypeVolumes, orientation: str, positions: np.ndarray
) -> np.ndarray:
    """Return candidate CCF centres (whole, half) for each plane position."""
    mask = (volumes.density > 0.15).cpu().numpy()
    voxel = volumes.voxel_mm
    rows = []
    for position in positions:
        if orientation == "coronal":
            index = int(position / voxel)
            if index >= mask.shape[0] or mask[index].sum() < 50:
                continue
            dv, lateral = (np.argwhere(mask[index]).mean(0) + 0.5) * voxel
            for ml in (0.0, lateral, -lateral):
                rows.append((position, dv, CCF_MIDLINE_ML_MM + ml))
        else:
            index = int(abs(position - CCF_MIDLINE_ML_MM) / voxel)
            if index >= mask.shape[2] or mask[:, :, index].sum() < 50:
                continue
            ap, dv = (np.argwhere(mask[:, :, index]).mean(0) + 0.5) * voxel
            rows.append((ap, dv, position))
    return np.array(rows)


def _on_lower_half(params: torch.Tensor, orientation: str) -> torch.Tensor:
    """Move sagittal poses to the lower ML half.

    The volumes are mirror-symmetric, so a sagittal plane and its mirror image
    score the same. Refinement can cross the midline, and both would then count
    as different solutions. Coronal planes have no such twin: mirroring one
    also mirrors the section.
    """
    if orientation == "coronal":
        return params
    beyond = params[:, 2] > CCF_MIDLINE_ML_MM
    lower = params.clone()
    lower[beyond, 2] = 2 * CCF_MIDLINE_ML_MM - params[beyond, 2]
    lower[beyond, 4:6] = -params[beyond, 4:6]
    return lower


def _is_distinct(
    first: tuple[float, str, torch.Tensor], second: tuple[float, str, torch.Tensor]
) -> bool:
    """Return whether two candidates are different solutions."""
    if first[1] != second[1]:
        return True
    gap = (first[2] - second[2]).abs()
    turn = float(torch.remainder(gap[3], 2 * np.pi))
    turn = min(turn, 2 * np.pi - turn)
    return float(gap[:3].norm()) > 0.4 or turn > np.deg2rad(15)


def _best_distinct(
    params: torch.Tensor, value: torch.Tensor, orientation: str, limit: int
) -> list[tuple[float, str, torch.Tensor]]:
    """Return up to ``limit`` distinct solutions, best first."""
    params = _on_lower_half(params, orientation)
    kept: list[tuple[float, str, torch.Tensor]] = []
    for row in value.argsort(descending=True).tolist():
        candidate = (float(value[row]), orientation, params[row])
        if all(_is_distinct(candidate, other) for other in kept):
            kept.append(candidate)
        if len(kept) == limit:
            break
    return kept


def _exhaustive(
    volumes: TypeVolumes,
    scorer: PoseScorer,
    orientation: str,
    scale_center: float,
    keep: int,
    window_mm: tuple[float, float] | None,
) -> torch.Tensor:
    """Score a grid of planes and return its best, mutually different starts."""
    device = volumes.prob.device
    limit = 13.0 if orientation == "coronal" else CCF_MIDLINE_ML_MM
    positions: np.ndarray = np.arange(0.4, limit, 0.3)
    if window_mm is not None:
        positions = np.linspace(*window_mm, 7)
    centres = _slab_centres(volumes, orientation, positions)
    if not len(centres):
        axis = "AP" if orientation == "coronal" else "ML"
        raise ValueError(
            f"No brain tissue at {axis} {positions[0]:.2f}-{positions[-1]:.2f} mm; "
            "check position_mm and position_tolerance_mm in the hints"
        )
    # Sagittal sections are longer, so their centre is less certain.
    reach = 1.0 if orientation == "coronal" else 1.5
    steps = np.arange(-reach, reach + 0.01, 0.5)
    shifts = np.array([(a, b) for a in steps for b in steps])
    centres = (centres[:, None] + shifts @ BASE_FRAMES[orientation][:, :2].T).reshape(
        -1, 3
    )
    angles = np.deg2rad(np.arange(0, 360, 10.0))
    # (x, y) scales after the in-plane rotation: isotropic, larger, and
    # stretched along DV as sections often are relative to the CCF.
    scales = np.log(scale_center * np.array([[1.0, 1.0], [1.1, 1.1], [0.95, 1.1]]))
    centre_i, angle_i, scale_i = np.meshgrid(
        np.arange(len(centres)),
        np.arange(len(angles)),
        np.arange(len(scales)),
        indexing="ij",
    )
    grid = np.zeros((centre_i.size, len(PARAMETERS)), dtype=np.float32)
    grid[:, :3] = centres[centre_i.ravel()]
    grid[:, 3] = angles[angle_i.ravel()]
    grid[:, 6:8] = scales[scale_i.ravel()]
    starts = torch.from_numpy(grid).to(device)
    with torch.no_grad():
        score = torch.cat(
            [
                scorer.score(chunk, orientation, linear=False)
                for chunk in starts.split(4096)
            ]
        )
    leading = score.topk(min(4000, len(score)))
    # The best start of every coarse cell keeps the candidates diverse.
    rows = starts[leading.indices]
    unit = torch.tensor([0.7, 0.7, 0.7, np.deg2rad(20)], device=device)
    key = torch.round(rows[:, :4] / unit).long().cpu().numpy()
    _, first = np.unique(key, axis=0, return_index=True)
    return rows[torch.from_numpy(np.sort(first)[:keep]).to(device)]


def search_pose(
    pyramid: Sequence[TypeVolumes],
    cells: SectionCells,
    *,
    orientations: tuple[str, ...] = ("coronal", "sagittal"),
    scale_center: float = 1.05,
    keep: int = 64,
    finalists: int = 4,
    window_mm: tuple[float, float] | None = None,
    seed: int = 0,
) -> list[Pose]:
    """Find the plane of a section without any initial guess.

    Args:
        pyramid: Three volumes from strongly smoothed to fine. The first
            carries the exhaustive search, the others the refinement.
        cells: Section cells.
        orientations: Orientations to try.
        scale_center: Expected CCF size over section size.
        keep: Starts refined on the first level.
        finalists: Distinct solutions refined on the last level.
        window_mm: Range the plane position must stay in: AP for coronal
            sections, ML below the midline for sagittal ones; the whole brain
            when ``None``.
        seed: Seed of the cell samples.

    Returns:
        Refined poses, best first, one per distinct solution.

    Raises:
        ValueError: If there is no brain tissue in the wanted range.
    """
    smooth, middle, fine = pyramid
    quick = PoseScorer(smooth, cells, sample=1000, seed=seed)
    first = PoseScorer(smooth, cells, sample=3000, seed=seed + 1)
    second = PoseScorer(middle, cells, sample=5000, seed=seed + 2)
    third = PoseScorer(fine, cells, sample=15000, seed=seed + 3)
    pool: list[tuple[float, str, torch.Tensor]] = []
    frames = [frame for name in orientations for frame in ORIENTATION_FRAMES[name]]
    for orientation in frames:
        starts = _exhaustive(smooth, quick, orientation, scale_center, keep, window_mm)
        params, value = _refine(
            first,
            starts,
            orientation,
            steps=60,
            scale_center=scale_center,
            rate=2.0,
            window_mm=window_mm,
        )
        leading = _best_distinct(params, value, orientation, 12)
        params, value = _refine(
            second,
            torch.stack([row for _, _, row in leading]),
            orientation,
            steps=50,
            scale_center=scale_center,
            rate=1.0,
            window_mm=window_mm,
        )
        pool += _best_distinct(params, value, orientation, finalists)
    pool.sort(key=lambda item: -item[0])
    pool = pool[:finalists]
    final: list[tuple[float, str, torch.Tensor]] = []
    for orientation in {item[1] for item in pool}:
        params, value = _refine(
            third,
            torch.stack([row for _, name, row in pool if name == orientation]),
            orientation,
            steps=60,
            scale_center=scale_center,
            rate=0.7,
            window_mm=window_mm,
        )
        final += _best_distinct(params, value, orientation, finalists)
    final.sort(key=lambda item: -item[0])
    return [
        Pose(name, row.double().cpu().numpy(), cells.origin_um, value)
        for value, name, row in final
    ]


def mirrored(pose: Pose) -> Pose:
    """Return the equivalent pose on the other hemisphere (reflected section)."""
    params = pose.params.copy()
    params[2] = 2 * CCF_MIDLINE_ML_MM - params[2]
    return replace(pose, params=params)
