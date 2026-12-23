"""Low-resolution nuclear image of a section with its place in microns."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr
from scipy import ndimage

from merxen.ccf_registration.image_term import ImageTerm, NisslVolume
from merxen.ccf_registration.pose import Pose
from merxen.ccf_registration.tissue import TissueMask
from merxen.enrichment.enrich import resolve_px_to_um_transform
from merxen.platforms import platform_spec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SectionImage:
    """Nuclear image at a few microns per pixel.

    Attributes:
        values: ``(ny, nx)`` intensities; exact zeros are preserved.
        um_per_px: Pixel edge.
        origin_um: Section ``(x, y)`` of the outer corner of pixel ``(0, 0)``.
    """

    values: np.ndarray
    um_per_px: float
    origin_um: tuple[float, float]


def load_section_image(
    store: Path,
    platform: str,
    *,
    channel: str,
    original_data_path: Path | None,
    transform_path: Path | None,
    target_um: float = 7.0,
) -> SectionImage | None:
    """Read the nuclear channel at about ``target_um`` per pixel.

    The transforms stored with the images are identities on both platforms, so
    the pixel size and the origin come from the platform's own metadata.
    Without them the image cannot be placed and is not used.

    Args:
        store: SpatialData store.
        platform: ``XENIUM`` or ``MERSCOPE``.
        channel: Channel name.
        original_data_path: Raw data folder (or built store) with the metadata.
        transform_path: Explicit transform file.
        target_um: Wanted pixel size.

    Returns:
        The image, or ``None`` when it cannot be read or placed.
    """
    if transform_path is None and original_data_path:
        # Raw MERSCOPE folders keep the transform beside the mosaics; other
        # platforms have no such file.
        beside = original_data_path / "images/micron_to_mosaic_pixel_transform.csv"
        transform_path = beside if beside.is_file() else None
    try:
        x_transform, y_transform = resolve_px_to_um_transform(
            platform, original_data_path or store, transform_path
        )
    except (FileNotFoundError, ValueError) as error:
        logger.warning("Section image not used, its pixel size is unknown: %s", error)
        return None
    if abs(x_transform[1]) > 1e-9 or abs(y_transform[0]) > 1e-9:
        logger.warning("Section image not used: its transform is not axis-aligned")
        return None
    root: Any = zarr.open_group(store, mode="r", use_consolidated=False)
    key = platform_spec(platform).native_image_key
    if f"images/{key}" not in root:
        logger.warning("Section image not used: %s is missing", key)
        return None
    source = root[f"images/{key}"]
    labels = [str(item["label"]) for item in source.attrs["ome"]["omero"]["channels"]]
    if channel not in labels:
        logger.warning("Section image not used: no channel %s in %s", channel, labels)
        return None
    index = labels.index(channel)
    full_shape = source["s0"].shape
    base_um = (x_transform[0] + y_transform[1]) / 2
    candidates = [source[name] for name, _ in source.arrays()]
    cached = f"images/_napari_compare_imgpyr__{key}__ds4"
    if cached in root:
        candidates += [root[cached][name] for name, _ in root[cached].arrays()]
    usable = [
        level
        for level in candidates
        if base_um * full_shape[1] / level.shape[1] <= target_um * 1.05
        and level.shape[0] == full_shape[0]
    ]
    level = min(usable, key=lambda item: item.shape[1])
    level_um = base_um * full_shape[1] / level.shape[1]
    factor = max(1, round(target_um / level_um))
    values = _block_mean(level, index, factor)
    # The affine gives pixel centres; half a pixel leads to the outer corner.
    origin = (
        x_transform[2] - x_transform[0] / 2,
        y_transform[2] - y_transform[1] / 2,
    )
    return SectionImage(values, level_um * factor, origin)


def _block_mean(level: zarr.Array, channel: int, factor: int) -> np.ndarray:
    """Average blocks of pixels, reading a band of rows at a time."""
    _, height, width = level.shape
    ny, nx = height // factor, width // factor
    out = np.empty((ny, nx), dtype=np.float32)
    band = max(1, 4096 // factor)
    for start in range(0, ny, band):
        stop = min(start + band, ny)
        part = np.asarray(
            level[channel, start * factor : stop * factor, : nx * factor],
            dtype=np.float32,
        )
        out[start:stop] = part.reshape(stop - start, factor, nx, factor).mean((1, 3))
    return out


def build_image_term(
    image: SectionImage,
    mask: TissueMask,
    pose: Pose,
    nissl: NisslVolume,
    *,
    weight: float,
    pixel_um: float = 50.0,
) -> ImageTerm:
    """Prepare the comparison of the nuclear image with the Nissl volume.

    Very bright objects (fibres, bubbles) are left out with a margin.

    Args:
        image: Section image.
        mask: Tissue outline.
        pose: Start pose.
        nissl: Nissl volume.
        weight: Weight in the combined score.
        pixel_um: Approximate pixel size of the comparison.
    """
    factor = max(1, round(pixel_um / image.um_per_px))
    ny, nx = (size // factor for size in image.values.shape)
    values = image.values[: ny * factor, : nx * factor]
    background = float(np.percentile(values[values > 0], 5))
    bright = float(np.percentile(values, 99.5))
    typical = float(np.percentile(values[values > background], 98))
    debris = ndimage.gaussian_filter((values > 3 * typical).astype(np.float32), 3)
    scaled = np.clip((values - background) / max(bright - background, 1e-6), 0, 1)
    blocks = (ny, factor, nx, factor)
    small = scaled.reshape(blocks).mean((1, 3))
    clean = debris.reshape(blocks).max((1, 3)) <= 0.05
    size = image.um_per_px * factor
    rows, columns = np.mgrid[0:ny, 0:nx]
    centres = (np.stack([columns, rows], -1) + 0.5) * size + np.array(image.origin_um)
    index = np.floor((centres - np.array(mask.lower_um)) / mask.pixel_um).astype(int)
    height, width = mask.tissue.shape
    inside = (index >= 0).all(-1) & (index[..., 0] < width) & (index[..., 1] < height)
    tissue = np.zeros((ny, nx), dtype=bool)
    tissue[inside] = mask.tissue[index[inside][:, 1], index[inside][:, 0]]
    device = nissl.values.device

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    return ImageTerm(
        tensor(small),
        tensor(tissue & clean),
        tensor((centres - pose.origin_um) / 1000.0),
        nissl,
        pose.orientation,
        weight,
    )
