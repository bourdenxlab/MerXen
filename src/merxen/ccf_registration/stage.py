"""Register one mouse section to the Allen CCFv3 and write every result."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from merxen.ccf_registration.artifacts import (
    MANUAL,
    REASONS,
    FlaggedArea,
    find_artifacts,
    find_loose_pieces,
    flag_points,
    flagged_features,
    grow_outside_brain,
    lies_outside_brain,
)
from merxen.ccf_registration.atlas import REGION_LEVELS, CcfAtlas
from merxen.ccf_registration.bundle import save_fit
from merxen.ccf_registration.config import CcfRegistrationConfig
from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM
from merxen.ccf_registration.cortex import (
    cortical_annotations,
    cortical_pieces,
    pial_is_estimated,
)
from merxen.ccf_registration.density import TypeVolumes
from merxen.ccf_registration.fit import SectionFit, fit_warp, section_to_ccf
from merxen.ccf_registration.hints import RegistrationHints
from merxen.ccf_registration.image_term import ImageTerm
from merxen.ccf_registration.landmark_term import LandmarkTerm
from merxen.ccf_registration.outline import OutlineTerm
from merxen.ccf_registration.pose import (
    Pose,
    SectionCells,
    area_centroid,
    plane_position,
    search_pose,
)
from merxen.ccf_registration.quicknii import IMAGE_NAME, write_visualign
from merxen.ccf_registration.reference import CcfReference
from merxen.ccf_registration.section_image import (
    SectionImage,
    build_image_term,
    load_section_image,
)
from merxen.ccf_registration.section_map import (
    EXCLUDED_PARCEL,
    annotate_points,
    build_section_map,
    region_features,
)
from merxen.ccf_registration.store_io import (
    copied_ccf_columns,
    points_with_ccf_columns,
    read_table_obs,
    replace_store_parts,
    table_names,
    without_ccf_columns,
)
from merxen.ccf_registration.tissue import (
    TissueMask,
    build_tissue_mask,
    mark_excluded,
)
from merxen.ccf_registration.warp import jacobian_determinant
from merxen.cortical_depth.frames import (
    ALIGNED_ELEMENT_SUFFIX,
    is_aligned_element_key,
)
from merxen.gpu_lock import gpu_lock_path_from_env, gpu_process_lock
from merxen.io.spatialdata_io import spatialdata_write_lock
from merxen.table_keys import clustered_table_key_suffix

logger = logging.getLogger(__name__)

# Provisional limits, from unseen reference animals: correct planes score at
# least 0.4 and beat the next plane by 0.4 except at the olfactory tip.
FAIL_SCORE = 0.2
REVIEW_SCORE = 0.5
REVIEW_GAP = 0.4
REVIEW_MISMATCH = 0.12
REVIEW_FLAGGED = 0.1
# Reasons whose tissue does not belong where it lies.
FOREIGN = (MANUAL, "extra_tissue")
# A loose piece is grown and the section fitted again until less is gained.
MAX_GROWING_ROUNDS = 4
MIN_GROWTH_UM2 = 5000.0
MIN_TYPED_CELLS = 2000

FLAGGED_AREAS = "ccf_flagged_areas.geojson"
# Files that not every run writes.
CORTICAL_ANNOTATION = "ccf_cortical_annotation.geojson"
REJECTED_CORTICAL_ANNOTATION = "ccf_cortical_annotation.rejected.geojson"
OPTIONAL_OUTPUTS = (
    CORTICAL_ANNOTATION,
    REJECTED_CORTICAL_ANNOTATION,
    "visualign.json",
    IMAGE_NAME,
)


@dataclass(frozen=True)
class Registration:
    """Result of the numerical part of the stage."""

    fit: SectionFit
    mask: TissueMask
    quality: dict[str, Any]
    flagged: list[FlaggedArea] = field(default_factory=list)


@dataclass(frozen=True)
class _Attempt:
    """One fit of the warp, without the cells of some areas.

    ``mask`` is the tissue the fit follows. In ``surface``, damaged tissue that
    lies in its place still counts, so the lines of the cortex run on over it.
    """

    fit: SectionFit
    mask: TissueMask
    surface: TissueMask
    scan: TissueMask
    outline: OutlineTerm
    picture: ImageTerm | None


def register_section(
    xy_um: np.ndarray,
    subclass: np.ndarray,
    reference: CcfReference,
    config: CcfRegistrationConfig,
    *,
    image: SectionImage | None = None,
    hints: RegistrationHints | None = None,
) -> Registration:
    """Find the plane and the warp of a section.

    Args:
        xy_um: ``(n, 2)`` cell positions.
        subclass: ``(n,)`` WMB subclass names; unknown names are ignored.
        reference: Prepared CCF reference.
        config: Stage settings.
        image: Nuclear image.
        hints: Manual corrections.

    The plane is searched once, with all cells. Folds, damage and foreign tissue
    are found after a first fit of the warp and left out of the next one.

    Returns:
        The fit, the tissue outline, the quality values and the flagged areas.

    Raises:
        ValueError: If too few cells carry a known subclass, or the hints
            exclude every cell or give an impossible position.
    """
    hints = hints or RegistrationHints()
    known = np.isfinite(xy_um).all(1)
    if not known.any():
        raise ValueError("No cell has a position")
    xy_um, subclass = xy_um[known], subclass[known]
    flagged = hints.flagged_areas()
    excluded = hints.excluded(xy_um)
    if excluded.all():
        raise ValueError("The exclude polygons in the hints cover every cell")
    outline_of = partial(
        build_tissue_mask,
        image=None if image is None else image.values,
        image_um=1.0 if image is None else image.um_per_px,
        image_origin_um=(0.0, 0.0) if image is None else image.origin_um,
        zero_is_unscanned=config.platform == "MERSCOPE",
    )
    whole = outline_of(xy_um)
    device = config.device
    pyramid = reference.search_volumes(device)
    codes = pd.Categorical(subclass, categories=pyramid[0].types).codes
    typed = (codes >= 0) & ~excluded
    if typed.sum() < MIN_TYPED_CELLS:
        raise ValueError(
            f"Only {int(typed.sum())} cells have a known WMB subclass; "
            f"{MIN_TYPED_CELLS} are needed"
        )
    origin = area_centroid(xy_um[~excluded])

    def cells_of(chosen: np.ndarray) -> SectionCells:
        return SectionCells(
            (xy_um[chosen] - origin) / 1000.0, codes[chosen].astype(np.int64), origin
        )

    cells = cells_of(typed)
    orientation = hints.orientation or (
        None if config.orientation == "auto" else config.orientation
    )
    window = hints.position_window(orientation)
    poses = search_pose(
        pyramid,
        cells,
        orientations=(orientation,) if orientation else ("coronal", "sagittal"),
        window_mm=window,
        seed=config.seed,
    )
    del pyramid
    _release(device)
    points = np.array([mark.xy_um for mark in hints.landmarks]).reshape(-1, 2)
    targets = np.array([mark.ccf_mm for mark in hints.landmarks]).reshape(-1, 3)
    if len(points):
        # Landmarks decide between candidate planes before the score does.
        poses = sorted(poses, key=lambda item: _residual(item, points, targets))
    pose = poses[0]
    brain, brain_voxel = reference.brain(device)
    nissl = None
    if image is not None and config.image_weight > 0:
        nissl = reference.nissl(device)
    volumes = reference.region_volumes(device)

    def attempt(areas: Sequence[FlaggedArea]) -> _Attempt:
        def masks(left_out: Sequence[FlaggedArea]) -> tuple[TissueMask, TissueMask]:
            def inside(points_um: np.ndarray) -> np.ndarray:
                found: np.ndarray = flag_points(left_out, points_um) != ""
                return found

            out = inside(xy_um)
            if not out.any():
                return whole, whole
            return mark_excluded(outline_of(xy_um[~out]), whole, xy_um, inside)

        out = flag_points(areas, xy_um) != ""
        scan, mask = masks(areas)
        _, surface = masks([area for area in areas if area.reason in FOREIGN])
        outline = OutlineTerm.build(
            mask, pose, brain, brain_voxel, weight=config.outline_weight
        )
        terms: list[Callable[..., torch.Tensor]] = [outline]
        picture = None
        if image is not None and nissl is not None:
            picture = build_image_term(
                image, mask, pose, nissl, weight=config.image_weight
            )
            terms.append(picture)
        if len(points):
            terms.append(LandmarkTerm.build(points, targets, pose, device))
        fit = fit_warp(
            volumes,
            cells_of(typed & ~out),
            pose,
            steps=150,
            sample=30000,
            strain_weight=config.strain_weight,
            bending_weight=config.bending_weight,
            image_term=lambda *state: torch.stack(
                [term(*state) for term in terms]
            ).sum(),
            window_mm=window,
            seed=config.seed,
        )
        return _Attempt(fit, mask, surface, scan, outline, picture)

    result = attempt(flagged)
    if config.flag_artifacts and pose.score >= FAIL_SCORE:
        found = _flag_artifacts(
            xy_um[~excluded],
            subclass[~excluded],
            result,
            attempt,
            hints,
            volumes,
            reference.atlas(),
            image,
        )
        if found is not None:
            flagged, result = found
    fit, scan = result.fit, result.scan
    outline, picture = result.outline, result.picture
    typed &= flag_points(flagged, xy_um) == ""
    params = torch.as_tensor(fit.pose.params[None], dtype=torch.float32, device=device)
    forward = torch.as_tensor(fit.forward, device=device)
    area = jacobian_determinant(torch.as_tensor(fit.forward), fit.grid)
    position = float(plane_position(params, fit.pose.orientation))
    if fit.pose.orientation != "coronal":
        # Hints and reports give the distance from the midline.
        position = CCF_MIDLINE_ML_MM - position
    quality: dict[str, Any] = {
        "plane_score": round(poses[0].score, 4),
        "plane_score_gap": (
            round(poses[0].score - poses[1].score, 4) if len(poses) > 1 else None
        ),
        "plane_position_mm": round(position, 3),
        "position_at_hint_limit": hints.at_position_limit(position),
        "fit_score": round(fit.score, 4),
        "outline_mismatch": round(
            float(outline.mismatch(params, forward, fit.grid)), 4
        ),
        "image_used": picture is not None,
        "min_area_change": round(float(area.min()), 3),
        "max_area_change": round(float(area.max()), 3),
        "typed_cells": int(typed.sum()),
        "hemisection": outline.side != 0,
        "scan_cut_fraction": round(scan.cut_fraction(), 4),
        **_flag_summary(flagged, xy_um),
    }
    if picture is not None:
        values = picture.correlation(params, forward, fit.grid)
        quality["image_correlation"] = round(
            float((values * picture.mask).sum() / picture.mask.sum()), 4
        )
    if len(points):
        residual = _landmark_errors(section_to_ccf(fit, points), targets)
        quality["landmark_error_um"] = np.round(residual * 1000, 1).tolist()
    quality["status"], quality["reasons"] = match_status(quality)
    return Registration(fit, result.surface, quality, flagged)


def _flag_artifacts(
    xy_um: np.ndarray,
    subclass: np.ndarray,
    first: _Attempt,
    attempt: Callable[[Sequence[FlaggedArea]], _Attempt],
    hints: RegistrationHints,
    volumes: TypeVolumes,
    atlas: CcfAtlas,
    image: SectionImage | None,
) -> tuple[list[FlaggedArea], _Attempt] | None:
    """Find what does not belong to intact brain and fit again without it.

    Returns:
        All flagged areas, manual ones included, and the last fit; ``None``
        when nothing was found.
    """
    areas = find_artifacts(xy_um, subclass, first.fit, volumes, atlas, image)
    loose = hints.without_kept(find_loose_pieces(xy_um))
    flagged = hints.flagged_areas([*areas, *loose])
    if len(flagged) == len(hints.exclude):
        return None
    result = attempt(flagged)
    # The atlas brain no longer reaches for the pieces: those it covers all the
    # same belong to it.
    outside = [
        piece for piece in loose if lies_outside_brain(piece, xy_um, result.fit, atlas)
    ]
    if len(outside) < len(loose):
        flagged = hints.flagged_areas([*areas, *outside])
        result = attempt(flagged)
    # Every fit without more of a piece lets go of the part that touches the
    # section, which then lies outside the brain as well.
    for _ in range(MAX_GROWING_ROUNDS if outside else 0):
        grown = grow_outside_brain(outside, xy_um, result.fit, atlas)
        gain_um2 = sum(piece.shape.area for piece in grown) - sum(
            piece.shape.area for piece in outside
        )
        if gain_um2 < MIN_GROWTH_UM2:
            break
        outside = grown
        flagged = hints.flagged_areas([*areas, *outside])
        result = attempt(flagged)
    return flagged, result


def _flag_summary(flagged: Sequence[FlaggedArea], xy_um: np.ndarray) -> dict[str, Any]:
    """Count the cells and the area of each reason."""
    reasons = flag_points(flagged, xy_um)
    return {
        "flagged_cell_fraction": round(float((reasons != "").mean()), 4),
        "flagged": {
            reason: {
                "areas": sum(area.reason == reason for area in flagged),
                "area_mm2": round(
                    sum(a.shape.area for a in flagged if a.reason == reason) / 1e6, 3
                ),
                "cells": int((reasons == reason).sum()),
            }
            for reason in REASONS
            if any(area.reason == reason for area in flagged)
        },
    }


def _landmark_errors(found: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Return the distances to the targets or, if closer, to their mirror."""
    mirror = targets * np.array([1, 1, -1]) + np.array([0, 0, 2 * CCF_MIDLINE_ML_MM])
    direct = np.linalg.norm(found - targets, axis=1)
    flipped = np.linalg.norm(found - mirror, axis=1)
    closer: np.ndarray = direct if direct.sum() <= flipped.sum() else flipped
    return closer


def _residual(pose: Pose, points: np.ndarray, targets: np.ndarray) -> float:
    return float(np.median(_landmark_errors(pose.apply(points), targets)))


def _release(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def match_status(quality: dict[str, Any]) -> tuple[str, list[str]]:
    """Judge a registration as ``pass``, ``review`` or ``fail``.

    Args:
        quality: Values collected by ``register_section``.

    Returns:
        The status and the reasons for anything but ``pass``.
    """
    reasons = []
    if quality.get("position_at_hint_limit"):
        reasons.append(
            f"plane stopped at the limit of the position hint "
            f"({quality['plane_position_mm']} mm)"
        )
    if quality["plane_score"] < FAIL_SCORE:
        score = f"plane score {quality['plane_score']} below {FAIL_SCORE}"
        return "fail", [score, *reasons]
    if quality["plane_score"] < REVIEW_SCORE:
        reasons.append(f"plane score {quality['plane_score']} below {REVIEW_SCORE}")
    gap = quality["plane_score_gap"]
    if gap is not None and gap < REVIEW_GAP:
        reasons.append(f"another plane fits nearly as well (gap {gap})")
    if quality["outline_mismatch"] > REVIEW_MISMATCH:
        reasons.append(f"outline mismatch {quality['outline_mismatch']:.1%}")
    if quality["min_area_change"] < 0.3 or quality["max_area_change"] > 3:
        reasons.append("strong local deformation")
    flagged = quality.get("flagged_cell_fraction", 0.0)
    if flagged > REVIEW_FLAGGED:
        reasons.append(f"{flagged:.0%} of the cells lie in flagged areas")
    return ("review" if reasons else "pass"), reasons


def choose_label_table(store: Path, preferred: list[str], subclass_column: str) -> str:
    """Return the table whose cell types drive the registration.

    Aligned copies are never used: the fit belongs to the section's own frame.

    Args:
        store: SpatialData store.
        preferred: Table keys to try first.
        subclass_column: Column that must exist.

    Raises:
        ValueError: If no table has cell-type labels.
    """
    names = [name for name in table_names(store) if not is_aligned_element_key(name)]
    clustered = [name for name in names if clustered_table_key_suffix(name) is not None]
    # ProSeg cells first: the pipeline's default segmentation.
    clustered.sort(key=lambda name: ("proseg_clustering" not in name, name))
    for name in [key for key in preferred if key in names] + clustered:
        obs, coordinates = read_table_obs(store, name)
        if subclass_column in obs and coordinates is not None:
            return name
    raise ValueError(
        f"No table with cell types ({subclass_column}); run clustering first"
    )


def run_ccf_registration(config: CcfRegistrationConfig) -> dict[str, Path]:
    """Register one section and write the results.

    Args:
        config: Stage settings.

    Returns:
        Written files by name.
    """
    if is_aligned_element_key(config.points_key):
        raise ValueError(
            f"points_key={config.points_key!r} is in the frame of the paired "
            "section; use the native transcripts"
        )
    store = Path(config.latest_zarr_path).resolve(strict=True)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference = CcfReference.open(config.reference_dir)
    hints = RegistrationHints.read(config.hints_path)
    # Under the lock when the stage writes: another writer may be swapping a
    # table. A read-only run must not need a lock file beside the store.
    with spatialdata_write_lock(store) if config.write_spatialdata else nullcontext():
        label_table = choose_label_table(
            store, config.label_table_keys, config.subclass_column
        )
        obs, xy_um = read_table_obs(store, label_table)
    assert xy_um is not None
    image = load_section_image(
        store,
        config.platform,
        channel=config.nuclear_channel,
        original_data_path=config.original_data_path,
        transform_path=config.transform_path,
    )
    logger.info("[%s] Cell types from %s", config.dataset_name, label_table)
    # A run on the CPU must not queue behind other users' GPU work.
    on_gpu = config.device.startswith("cuda")
    with gpu_process_lock(gpu_lock_path_from_env()) if on_gpu else nullcontext():
        result = register_section(
            xy_um,
            obs[config.subclass_column].astype(str).to_numpy(),
            reference,
            config,
            image=image,
            hints=hints,
        )
    if result.flagged:
        logger.warning(
            "[%s] No region, and no depth from the automatic lines, for %.1f%% of the "
            "cells: %s",
            config.dataset_name,
            100 * result.quality["flagged_cell_fraction"],
            ", ".join(
                f"{reason} ({part['areas']} areas, {part['cells']} cells)"
                for reason, part in result.quality["flagged"].items()
            ),
        )
    atlas = reference.atlas()
    paths = _write_outputs(config, output, result, atlas, xy_um, image, label_table)
    if config.write_spatialdata:
        _write_store(config, store, result, atlas, list(paths.values()))
    return paths


def _write_outputs(
    config: CcfRegistrationConfig,
    output: Path,
    result: Registration,
    atlas: CcfAtlas,
    xy_um: np.ndarray,
    image: SectionImage | None,
    label_table: str,
) -> dict[str, Path]:
    fit, mask = result.fit, result.mask
    # A file of an earlier run must not pass for a result of this one.
    for name in OPTIONAL_OUTPUTS:
        (output / name).unlink(missing_ok=True)
    position = section_to_ccf(fit, xy_um[np.isfinite(xy_um).all(1)])
    summary = {
        "dataset_name": config.dataset_name,
        "platform": config.platform,
        "label_table": label_table,
        "orientation": fit.pose.orientation.removesuffix("_mirrored"),
        "mean_ccf_mm": np.round(position.mean(0), 3).tolist(),
        "plane_normal": np.round(fit.pose.normal(), 4).tolist(),
        "tilt_deg": np.round(np.degrees(fit.pose.params[4:6]), 2).tolist(),
        "in_plane_rotation_deg": round(float(np.degrees(fit.pose.params[3])) % 360, 2),
        "hemisphere_known": False,
        "quality": result.quality,
    }
    paths = save_fit(fit, output, summary)
    paths["summary"] = output / "ccf_registration_summary.json"
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n")
    section = build_section_map(fit, atlas, mask)
    for level in REGION_LEVELS:
        path = output / f"ccf_regions_{level}.geojson"
        path.write_text(json.dumps(region_features(section, atlas, level, mask)))
        paths[f"regions_{level}"] = path
    paths["flagged_areas"] = output / FLAGGED_AREAS
    paths["flagged_areas"].write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": flagged_features(result.flagged),
            }
        )
    )
    # Written even for a failed match, but under a name the depth stage never
    # picks up.
    pieces = cortical_pieces(fit, atlas, section, mask)
    failed = result.quality["status"] == "fail"
    path = output / (REJECTED_CORTICAL_ANNOTATION if failed else CORTICAL_ANNOTATION)
    if pieces:
        lines = cortical_annotations(pieces, section, atlas, mask, result.flagged)
        path.write_text(json.dumps(lines))
        paths["cortical_annotation"] = path
    if image is not None:
        written = write_visualign(fit, image, output)
        paths["visualign"], paths["visualign_image"] = written
    return paths


def _write_store(
    config: CcfRegistrationConfig,
    store: Path,
    result: Registration,
    atlas: CcfAtlas,
    files: list[Path],
) -> None:
    """Add the columns to every cell table and to the transcripts.

    Aligned copies of a table are in the frame of the paired section, where
    this fit is wrong: they take the columns of their native table. No table or
    transcripts keep columns of an earlier registration.
    """
    fit, mask = result.fit, result.mask
    section = build_section_map(fit, atlas, mask)
    pieces = cortical_pieces(fit, atlas, section, mask)
    status = result.quality["status"]

    def cell_columns(xy_um: np.ndarray) -> pd.DataFrame:
        reasons = flag_points(result.flagged, xy_um)
        frame = annotate_points(fit, atlas, section, xy_um, excluded=reasons != "")
        cortical = (frame["ccf_division"] == "Isocortex").to_numpy()
        frame["ccf_pia_estimated"] = pial_is_estimated(pieces, xy_um, cortical)
        frame["ccf_excluded"] = reasons != ""
        frame["ccf_exclusion_reason"] = pd.Categorical(
            np.where(reasons == "", "none", reasons), categories=["none", *REASONS]
        )
        frame["ccf_match_status"] = pd.Categorical([status] * len(frame))
        return frame

    def transcript_columns(xy_um: np.ndarray) -> dict[str, np.ndarray]:
        points = section_to_ccf(fit, xy_um)
        columns: dict[str, np.ndarray] = {
            f"ccf_{axis}_mm": points[:, index].astype(np.float32)
            for index, axis in enumerate(("ap", "dv", "ml"))
        }
        parcels = atlas.parcel_at(points).astype(np.int16)
        for area in result.flagged:
            parcels[area.contains(xy_um)] = EXCLUDED_PARCEL
        columns["ccf_parcellation_index"] = parcels
        return columns

    points_key = config.points_key if config.annotate_transcripts else None
    with spatialdata_write_lock(store):
        observations: dict[str, pd.DataFrame] = {}
        # Native tables first: their aligned copies take the columns from them.
        for name in sorted(table_names(store), key=is_aligned_element_key):
            obs, xy_um = read_table_obs(store, name)
            new: pd.DataFrame | None = None
            if is_aligned_element_key(name):
                native = name.removesuffix(ALIGNED_ELEMENT_SUFFIX)
                if native in observations:
                    new = copied_ccf_columns(
                        store, native, observations[native], name, obs
                    )
            elif xy_um is not None:
                new = cell_columns(xy_um).set_axis(obs.index)
            kept = without_ccf_columns(obs)
            if new is not None:
                observations[name] = pd.concat([kept, new], axis=1)
                continue
            logger.warning(
                "[%s] %s has no cell positions of this section; no CCF columns",
                config.dataset_name,
                name,
            )
            if len(kept.columns) < len(obs.columns):
                observations[name] = kept
        written = replace_store_parts(
            store,
            observations,
            points_key=points_key,
            point_columns=transcript_columns if config.annotate_transcripts else None,
            stale_points=[
                key for key in points_with_ccf_columns(store) if key != points_key
            ],
            files=files,
            workers=config.n_jobs,
        )
    logger.info(
        "[%s] CCF columns in %d tables and %d transcripts",
        config.dataset_name,
        len(observations),
        written,
    )
