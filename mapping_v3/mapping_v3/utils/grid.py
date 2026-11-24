from __future__ import annotations
from typing import List, Tuple, Optional
from mapping_v3.custom_types import Waypoint
from mapping_v3.config import Config as cfg

class Grid:
    """
    Generates a standard waypoint grid for drone/vehicle navigation.

    The class initializes a rectangular search area and automatically calculates
    a zigzag (lawnmower pattern) route. The waypoint generation occurs upon
    instantiation.

    Note:
        Coordinate System Orientation:
        * X-axis: Forward (+) / Backward (-)
        * Y-axis: Left (+) / Right (-)
    """
    def __init__(
        self,
        search_width: float = cfg.search_area_width,
        search_height: float = cfg.search_area_height,
        grid_spacing: float = cfg.grid_spacing,
        start_offset: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.search_width = search_width
        self.search_height = search_height
        self.grid_spacing = grid_spacing
        self._current_index = 0
        self.start_offset = start_offset
        self._waypoints = self.generate()

    def generate(self) -> List[Waypoint]:
        """
        Calculates and builds the sequential list of waypoints for area scanning.

        The algorithm distributes the points across the grid based on the defined
        spacing. The path direction inverts at each column change to create a
        continuous zigzag path.

        Returns
        -------
        List[Waypoint]:
            A sequential list where each element represents a single waypoint in
            the path, ordered from start to finish (zero-indexed).
        """
        waypoints: List[Waypoint] = []

        eps = 1e-9
        grid_col = int(self.search_width / self.grid_spacing + eps) + 1
        grid_row = int(self.search_height / self.grid_spacing + eps) + 1

        n_waypoints = grid_col*grid_row

        for wp in range(n_waypoints):
            col = wp//grid_row
            if (col%2 == 0):
                row = (wp%grid_row)
            else:
                row = (grid_row-1) - (wp%grid_row)

            x_wp = (self.start_offset[0] - self.grid_spacing*row)
            y_wp = (self.start_offset[1] + self.grid_spacing*col)

            waypoints.append({
                "x": x_wp,
                "y": y_wp,
                "index": wp,
                "visited": False,
                "row": row,
                "column": col,
            })
        return waypoints

    def go_to_next(self) -> None:
        """
        Advances to the next waypoint in the path.
        Marks the current waypoint as visited before incrementing the index.
        """
        self._mark_visited_waypoint()
        self._current_index += 1

    def get_waypoint(self) -> Optional[Waypoint]:
        """
        Returns the next waypoint in the path.

        Returns
        -------
        Optional[Waypoint]
            The next waypoint in the sequence, or None if the end of the
            path has been reached.
        """
        if (self._current_index < len(self._waypoints)):
            return self._waypoints[self._current_index]
        return None

    def _mark_visited_waypoint(self) -> None:
        """
        Marks the waypoint at the current index as visited.
        """
        if  0 <= self._current_index < len(self._waypoints):
            self._waypoints[self._current_index]["visited"] = True

def test():
    grid = Grid(start_offset=cfg.grid_start_offset)
    grid.generate()
    for wp in grid._waypoints:
        print(f"[{wp['index']:02}] x={wp['x']:.2f}; y={wp['y']:.2f}")

if __name__ == "__main__":
    test()
