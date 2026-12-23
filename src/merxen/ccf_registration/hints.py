"""Optional manual corrections of a section registration."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from shapely import make_valid
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from merxen.ccf_registration.artifacts import (
    MANUAL,
    REASONS,
    FlaggedArea,
    flag_points,
    polygonal,
)
from merxen.ccf_registration.conventions import CCF_MIDLINE_ML_MM, CCF_SHAPE_MM


def _area_of(ring: Sequence[tuple[float, float]]) -> Polygon | MultiPolygon | None:
    """Return what a hand-drawn ring encloses, also where it crosses itself."""
    return polygonal(make_valid(Polygon(ring)))


class Landmark(BaseModel):
    """A section point and the CCF position it belongs to."""

    model_config = ConfigDict(extra="forbid")

    xy_um: tuple[float, float]
    ccf_mm: tuple[float, float, float]


class RegistrationHints(BaseModel):
    """Contents of a hints file; every field is optional.

    Attributes:
        orientation: Orientation of the section, if known.
        position_mm: Approximate plane position along the cutting axis: AP for
            coronal sections, distance from the midline for sagittal ones.
        position_tolerance_mm: Search range around ``position_mm``.
        landmarks: Matching points; they pull on the plane and the warp.
        exclude: Polygons (section microns) to ignore, such as a neighbouring
            section or a fold.
        keep: Polygons in which nothing is flagged automatically.
    """

    model_config = ConfigDict(extra="forbid")

    orientation: Literal["coronal", "sagittal"] | None = None
    position_mm: float | None = None
    position_tolerance_mm: float = Field(default=0.6, gt=0)
    landmarks: list[Landmark] = Field(default_factory=list)
    exclude: list[list[tuple[float, float]]] = Field(default_factory=list)
    keep: list[list[tuple[float, float]]] = Field(default_factory=list)

    @field_validator("exclude", "keep")
    @classmethod
    def _rings_have_an_area(
        cls, rings: list[list[tuple[float, float]]]
    ) -> list[list[tuple[float, float]]]:
        for number, ring in enumerate(rings, start=1):
            if len(ring) < 3 or _area_of(ring) is None:
                raise ValueError(
                    f"polygon {number} needs at least 3 points that enclose an area"
                )
        return rings

    @classmethod
    def read(cls, path: Path | str | None) -> RegistrationHints:
        """Read a JSON hints file; ``None`` gives empty hints."""
        if path is None:
            return cls()
        return cls.model_validate(json.loads(Path(path).read_text()))

    def position_window(self, orientation: str | None) -> tuple[float, float] | None:
        """Return the CCF range the plane position must stay in.

        Args:
            orientation: ``coronal``, ``sagittal`` or ``None`` when unknown.

        Returns:
            AP limits for a coronal section, ML limits on the lower half for a
            sagittal one, or ``None`` without a position hint.

        Raises:
            ValueError: If the orientation is unknown or the position lies
                outside the brain volume.
        """
        if self.position_mm is None:
            return None
        if orientation is None:
            raise ValueError("position_mm in the hints needs an orientation")
        centre, tolerance = self.position_mm, self.position_tolerance_mm
        if orientation == "sagittal":
            extent = CCF_MIDLINE_ML_MM
            meaning = "the distance from the midline, not the ML coordinate"
        else:
            extent, meaning = CCF_SHAPE_MM[0], "the CCF AP coordinate"
        if not 0 <= centre <= extent:
            raise ValueError(
                f"position_mm {centre:g} in the hints is outside the brain: for "
                f"{orientation} sections it is {meaning} (0 to {extent:g} mm)"
            )
        if orientation == "sagittal":
            centre = CCF_MIDLINE_ML_MM - centre
        return max(0.0, centre - tolerance), min(extent, centre + tolerance)

    def at_position_limit(self, position_mm: float) -> bool:
        """Return whether a plane position was stopped by the position hint.

        Args:
            position_mm: Position in the convention of ``position_mm``.
        """
        if self.position_mm is None:
            return False
        # The optimiser stops a few microns off the limit, on either side.
        reach = self.position_tolerance_mm - min(0.02, 0.1 * self.position_tolerance_mm)
        lowest = self.position_mm - self.position_tolerance_mm
        # Nothing lies beyond 0, so there it is not the hint that stops a plane.
        return position_mm >= self.position_mm + reach or (
            lowest > 0 and position_mm <= self.position_mm - reach
        )

    def flagged_areas(self, automatic: Sequence[FlaggedArea] = ()) -> list[FlaggedArea]:
        """Combine the excluded polygons with automatically found areas.

        Args:
            automatic: Areas found in the section; parts inside ``keep`` are
                dropped.

        Returns:
            The areas that get no region; automatic ones do not overlap.
        """
        areas = [
            FlaggedArea(MANUAL, shape)
            for ring in self.exclude
            if (shape := _area_of(ring))
        ]
        taken = unary_union([*map(_area_of, self.keep), *(a.shape for a in areas)])
        for area in sorted(automatic, key=lambda item: REASONS.index(item.reason)):
            rest = polygonal(area.shape.difference(taken))
            if rest is not None:
                areas.append(FlaggedArea(area.reason, rest))
                taken = taken.union(rest)
        return areas

    def without_kept(self, areas: Sequence[FlaggedArea]) -> list[FlaggedArea]:
        """Return the areas that ``keep`` does not mostly take back.

        Args:
            areas: Areas found in the section.
        """
        kept = unary_union([_area_of(ring) for ring in self.keep])
        left = []
        for area in areas:
            rest = polygonal(area.shape.difference(kept))
            if rest is not None and rest.area > 0.5 * area.shape.area:
                left.append(FlaggedArea(area.reason, rest))
        return left

    def excluded(self, xy_um: np.ndarray) -> np.ndarray:
        """Return which points lie in an excluded polygon."""
        found: np.ndarray = flag_points(self.flagged_areas(), xy_um) != ""
        return found
