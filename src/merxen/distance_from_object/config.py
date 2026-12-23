"""Settings of the distance-from-object stage that only some rows carry.

Kept out of ``merxen.config`` for the reason given in
``merxen.cortical_depth.config``.
"""

from __future__ import annotations

from merxen.config import DistanceFromObjectConfig


class DistanceFromObjectStageConfig(DistanceFromObjectConfig):
    """Distance-from-object settings as the command line reads them.

    Attributes:
        cortical_depth_skipped: The cortical-depth stage skipped this section,
            so no cell has a tissue annotation to select grey matter with.
    """

    cortical_depth_skipped: bool = False
