"""Export of a registration to the QuickNII / VisuAlign JSON format."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from skimage.io import imsave

from merxen.ccf_registration.fit import SectionFit, ccf_to_section
from merxen.ccf_registration.section_image import SectionImage

ATLAS_NAME = "ABA_Mouse_CCFv3_2017_25um.cutlas"
VOXEL_MM = 0.025
# QuickNII reads the section number from "_s001".
IMAGE_NAME = "section_s001.png"
ATLAS_SHAPE = (456, 528, 320)


def quicknii_anchoring(
    fit: SectionFit,
    width_px: int,
    height_px: int,
    um_per_px: float,
    origin_um: tuple[float, float] = (0.0, 0.0),
) -> list[float]:
    """Return the nine anchoring numbers of the unwarped plane.

    QuickNII describes the plane by the atlas voxel of the image's upper left
    corner and the vectors along its width and height. Its axes run left to
    right, posterior to anterior and inferior to superior.

    Args:
        fit: Section fit.
        width_px: Image width.
        height_px: Image height.
        um_per_px: Pixel size.
        origin_um: Section position of the image's upper left corner.
    """
    corners = np.array([[0, 0], [width_px, 0], [0, height_px]]) * um_per_px
    corners = corners + np.array(origin_um)
    ccf = fit.pose.apply(corners) / VOXEL_MM
    voxels = np.column_stack(
        [ccf[:, 2], ATLAS_SHAPE[1] - ccf[:, 0], ATLAS_SHAPE[2] - ccf[:, 1]]
    )
    vectors = [voxels[0], voxels[1] - voxels[0], voxels[2] - voxels[0]]
    return [float(value) for vector in vectors for value in vector]


def write_visualign(
    fit: SectionFit,
    image: SectionImage,
    directory: Path,
    *,
    spacing_um: float = 1000.0,
) -> tuple[Path, Path]:
    """Write the section image, its plane and a grid of warp markers.

    A marker moves the atlas drawn at ``(x, y)`` by the linear plane to
    ``(nx, ny)`` in the image.

    Args:
        fit: Section fit.
        image: Section image; it is saved in 8 bits beside the JSON.
        directory: Output folder.
        spacing_um: Marker distance.

    Returns:
        Paths of the JSON and of the PNG.
    """
    height_px, width_px = image.values.shape
    um_per_px, origin = image.um_per_px, np.array(image.origin_um)
    size = np.array([width_px, height_px]) * um_per_px
    axes = [np.arange(spacing_um / 2, length, spacing_um) for length in size]
    linear = np.stack(np.meshgrid(*axes), -1).reshape(-1, 2) + origin
    warped, _ = ccf_to_section(fit, fit.pose.apply(linear))
    markers = np.hstack([linear - origin, warped - origin]) / um_per_px
    anchoring = quicknii_anchoring(fit, width_px, height_px, um_per_px, image.origin_um)
    content = {
        "name": "visualign",
        "target": ATLAS_NAME,
        "target-resolution": list(ATLAS_SHAPE),
        "slices": [
            {
                "filename": IMAGE_NAME,
                "nr": 1,
                "width": width_px,
                "height": height_px,
                "anchoring": anchoring,
                "markers": np.round(markers, 2).tolist(),
            }
        ],
    }
    path = directory / "visualign.json"
    path.write_text(json.dumps(content, indent=1) + "\n")
    bright = max(float(np.percentile(image.values, 99.5)), 1e-6)
    pixels = np.round(np.clip(image.values / bright, 0, 1) * 255).astype(np.uint8)
    picture = directory / IMAGE_NAME
    imsave(picture, pixels, check_contrast=False)
    return path, picture
