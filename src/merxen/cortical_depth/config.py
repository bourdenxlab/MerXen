"""Settings of the cortical-depth stage that only some rows carry.

``merxen.config`` stays untouched because its content is part of the task hash
of the map-first hierarchy step (``HIERARCHY_SOURCES`` in
``workflows/lib/AnnotationReferences.groovy``).
"""

from __future__ import annotations

from merxen.config import CorticalDepthConfig


class CorticalDepthStageConfig(CorticalDepthConfig):
    """Cortical-depth settings as the command line reads them.

    Attributes:
        skip_without_annotation: Set for lines that the CCF registration writes
            only when it succeeds: a missing ``annotation_path`` then skips the
            stage instead of failing it.
    """

    skip_without_annotation: bool = False
