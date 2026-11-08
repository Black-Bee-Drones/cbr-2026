from __future__ import annotations

from typing import Optional

from mapping_v3.custom_types import XY


class SearchPath:
    """Lawnmower path made of straight lanes parallel to the takeoff x axis.

    Only the lane end points are stored: the drone flies the lanes
    continuously and looks for bases the whole time. Covers the same rectangle
    as the old stop-and-look grid (same corners).
    """

    def __init__(
        self,
        search_width: float,
        search_height: float,
        lane_spacing: float,
        start_offset: XY = (0.0, 0.0),
    ) -> None:
        self._points = self._build(search_width, search_height, lane_spacing, start_offset)
        self._index = 0

    @staticmethod
    def _build(width: float, height: float, spacing: float, offset: XY) -> list[XY]:
        n_lanes = max(1, int(width / spacing))
        n_rows = max(1, int(height / spacing))
        x_near = offset[0]
        x_far = offset[0] - spacing * (n_rows - 1)

        points: list[XY] = []
        for lane in range(n_lanes):
            y = offset[1] + spacing * lane
            ends = (x_near, x_far) if lane % 2 == 0 else (x_far, x_near)
            points.extend((x, y) for x in ends)
        return points

    @property
    def index(self) -> int:
        return self._index

    @property
    def points(self) -> list[XY]:
        return list(self._points)

    def __len__(self) -> int:
        return len(self._points)

    def current(self) -> Optional[XY]:
        if self._index < len(self._points):
            return self._points[self._index]
        return None

    def on_lane(self) -> bool:
        """True while heading to a lane end (odd index): the segment runs along x.

        Even indices are the transit from takeoff to the first lane and the
        sideways shifts between lanes.
        """
        return self._index % 2 == 1

    def advance(self) -> None:
        self._index += 1