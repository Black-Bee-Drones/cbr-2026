from __future__ import annotations
from typing import Dict, List, Tuple


class Grid:
    def __init__(
        self,
        search_width: float = 5.0,
        search_height: float = 5.0,
        grid_spacing: float = 1.25,
        initial_position: Tuple[float, float] = (0.0, 0.0),
        start_offset: Tuple[float, float] = (0.0, 0.0),
        points: int = 5,
    ) -> None:
        self.search_width = search_width
        self.search_height = search_height
        self.grid_spacing = grid_spacing
        self.initial_position = initial_position
        self.start_offset = start_offset
        self.points_per_column = points
        self.visited = set()
        self._waypoints = self.generate()
        self._current_index = 0
        self._initial_position = initial_position
        self._start_offset = start_offset

    def generate(self) -> List[Dict[str, float]]:
        waypoints = []
        next_index = 0
        num_columns = int(self.search_width)

        for column in range(int(num_columns)):
            x_size =  self._start_offset[0] + self._initial_position[0] + column * self.grid_spacing
            is_even = column % 2 == 0
            if is_even:
                row_indices = range(self.points_per_column)  
            else:
                row_indices = reversed(range(self.points_per_column))

            for row in row_indices:
                y_size = self._start_offset[1] + self._initial_position[1] + row * self.grid_spacing
                waypoints.append({"x": x_size, "y": y_size, "Index": next_index, "visited": False})
            next_index += 1
        return waypoints
    
    def check_validation(self):
        if self._current_index < len(self._waypoints):
            return self._waypoints[self._current_index]
        else:
            return None


    def next_waypoint(self):
        self.mark_visited_waypoint()
        self._current_index += 1


    def mark_visited_waypoint(self):
        if  0 <= self._current_index < len(self._waypoints):
            self._waypoints[self._current_index]["visited"] = True
            self.visited.add(self._current_index)


    def is_complete(self) -> bool:
        return self._current_index >= len(self._waypoints)

    def num_waypoints(self) -> int:
        return len(self._waypoints)

    def num_visited(self) -> int:
        return len(self.visited)

        