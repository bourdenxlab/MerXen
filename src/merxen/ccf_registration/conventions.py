"""Coordinate conventions of the CCF registration stage.

One place fixes every axis, origin and unit choice:

- **CCF points** are ``(ap, dv, ml)`` in millimetres from the anterior-dorsal
  corner of the CCFv3 volume, the ``x_ccf, y_ccf, z_ccf`` of the ABC atlas
  tables: AP grows to posterior, DV to ventral, ML across the midline.
- **CCF arrays** are indexed ``[ap, dv, ml]``; ``index = floor(mm / voxel)``.
  The ABC NIfTI and Allen NRRD headers describe another origin or wrong
  directions and are ignored on purpose.
- **Section points** are ``(x, y)`` in the native microns of the SpatialData
  cell tables, y pointing down as displayed.

The CCF is mirror-symmetric about ML = 5.7 mm, so neither an image nor cell
types reveal the true side of a section. A flipped coronal section is matched
on the other hemisphere; a flipped sagittal one needs the mirrored frame.
``ml`` here only follows the pose that was found; the stored
``hemisphere_known`` flag stays false unless the user declares the side.
"""

from __future__ import annotations

from typing import Final

import numpy as np

CCF_SHAPE_MM: Final[tuple[float, float, float]] = (13.2, 8.0, 11.4)
CCF_MIDLINE_ML_MM: Final = 5.7
AXIS_NAMES: Final[tuple[str, str, str]] = ("ap", "dv", "ml")

# Columns of A map the section's (x, y) to CCF for an upright section: x runs
# along ML (coronal) or AP (sagittal), y (down) runs along DV.
BASE_FRAMES: Final[dict[str, np.ndarray]] = {
    # rows ap, dv, ml; columns section x, section y, plane normal
    "coronal": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    "sagittal": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    # Same planes seen from the other side: the nose points right, not left.
    "sagittal_mirrored": np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
}
# Frames to search for each section orientation. A mirrored coronal section is
# a coronal section of the other hemisphere and needs no frame of its own.
ORIENTATION_FRAMES: Final[dict[str, tuple[str, ...]]] = {
    "coronal": ("coronal",),
    "sagittal": ("sagittal", "sagittal_mirrored"),
}


def fold_ml(ml: np.ndarray) -> np.ndarray:
    """Return the distance from the midline in millimetres.

    Args:
        ml: ML coordinates in millimetres.

    Returns:
        ``|ml - midline|``, identical for mirrored points.
    """
    return np.abs(np.asarray(ml) - CCF_MIDLINE_ML_MM)
