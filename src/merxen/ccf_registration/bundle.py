"""Save and load the section-to-CCF transform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from merxen.ccf_registration.fit import SectionFit
from merxen.ccf_registration.pose import PARAMETERS, Pose
from merxen.ccf_registration.warp import WarpGrid

FORMAT_VERSION = 1
JSON_NAME = "ccf_transform.json"
FIELD_NAME = "ccf_displacement.npz"


def save_fit(
    fit: SectionFit, directory: Path | str, metadata: dict[str, Any] | None = None
) -> dict[str, Path]:
    """Write a fit as JSON (plane) plus NPZ (both displacement fields).

    Args:
        fit: Section fit.
        directory: Output folder.
        metadata: Extra JSON-serialisable information, such as the QC values.

    Returns:
        The two paths.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    pose = fit.pose
    content = {
        "format_version": FORMAT_VERSION,
        "description": (
            "X_mm = origin_ccf_mm + matrix @ (u + forward(u)), "
            "u = (xy_um - origin_um) / 1000; X = (ap, dv, ml) in CCFv3 mm from "
            "the anterior-dorsal corner; midline ml = 5.7. ml sides cannot be "
            "told apart and follow the fit."
        ),
        "orientation": pose.orientation,
        "parameters": dict(zip(PARAMETERS, map(float, pose.params), strict=True)),
        "origin_um": [float(value) for value in pose.origin_um],
        "origin_ccf_mm": [float(value) for value in pose.params[:3]],
        "matrix": pose.matrix().tolist(),
        "score": float(fit.score),
        "grid": {
            "lower_mm": list(fit.grid.lower_mm),
            "spacing_mm": fit.grid.spacing_mm,
            "shape": list(fit.grid.shape),
            "control_every": fit.grid.control_every,
        },
        "metadata": metadata or {},
    }
    (root / JSON_NAME).write_text(json.dumps(content, indent=2) + "\n")
    np.savez_compressed(
        root / FIELD_NAME,
        forward=fit.forward.astype(np.float32),
        inverse=fit.inverse.astype(np.float32),
    )
    return {"transform": root / JSON_NAME, "displacement": root / FIELD_NAME}


def load_fit(directory: Path | str) -> tuple[SectionFit, dict[str, Any]]:
    """Read a fit written by ``save_fit``.

    Args:
        directory: Folder with the two files.

    Returns:
        The fit and its metadata.

    Raises:
        ValueError: If the format version is not supported.
    """
    root = Path(directory)
    content = json.loads((root / JSON_NAME).read_text())
    if content["format_version"] != FORMAT_VERSION:
        raise ValueError(f"Unsupported CCF transform {content['format_version']}")
    params = np.array([content["parameters"][name] for name in PARAMETERS])
    pose = Pose(
        content["orientation"],
        params,
        np.array(content["origin_um"]),
        content["score"],
    )
    grid = content["grid"]
    with np.load(root / FIELD_NAME) as fields:
        fit = SectionFit(
            pose,
            WarpGrid(
                (grid["lower_mm"][0], grid["lower_mm"][1]),
                grid["spacing_mm"],
                (grid["shape"][0], grid["shape"][1]),
                grid["control_every"],
            ),
            fields["forward"],
            fields["inverse"],
            content["score"],
        )
    return fit, content["metadata"]
