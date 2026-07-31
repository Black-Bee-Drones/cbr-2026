from __future__ import annotations

import math
from enum import Enum
from typing import Dict, List, Optional, Tuple


class PatternType(Enum):
    COLUMNS = "COLUMNS"
    ROWS = "ROWS"


class Direction(Enum):
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    RIGHT = "RIGHT"
    LEFT = "LEFT"


class Grid:
    def __init__(
        self,
        search_width: float = 5.0,
        search_height: float = 5.0,
        grid_spacing: float = 1.25,
        initial_position: Tuple[float, float] = (0.0, 0.0),
        start_offset: Tuple[float, float] = (0.0, 0.0),
        pattern_type: str = "COLUMNS",
        primary_direction: str = "FORWARD",
        transition_direction: str = "RIGHT",
    ):
        self.search_width = search_width
        self.search_height = search_height
        self.grid_spacing = grid_spacing
        self.initial_position = initial_position
        self.start_offset = start_offset
        self.pattern_type = PatternType(pattern_type)
        self.primary_direction = Direction(primary_direction)
        self.transition_direction = Direction(transition_direction)
        self.search_origin = (
            initial_position[0] + start_offset[0],
            initial_position[1] + start_offset[1],
        )
        self._waypoints = self._generate()
        self._current_index = 0
        self._visited = set()

    def _reverse(self, direction: Direction) -> Direction:
        return {
            Direction.FORWARD: Direction.BACKWARD,
            Direction.BACKWARD: Direction.FORWARD,
            Direction.RIGHT: Direction.LEFT,
            Direction.LEFT: Direction.RIGHT,
        }[direction]

    def _generate(self) -> List[Dict]:
        if self.pattern_type == PatternType.COLUMNS:
            return self._column_pattern()
        return self._row_pattern()

    def _column_pattern(self) -> List[Dict]:
        waypoints: List[Dict] = []
        num_columns = max(1, int(math.ceil(self.search_width / self.grid_spacing))) + 1
        points_per_column = (
            max(1, int(math.ceil(self.search_height / self.grid_spacing))) + 1
        )
        global_index = 0

        for col in range(num_columns):
            if self.transition_direction == Direction.RIGHT:
                y_pos = self.search_origin[1] - col * self.grid_spacing
            else:
                y_pos = self.search_origin[1] + col * self.grid_spacing

            direction = (
                self.primary_direction
                if col % 2 == 0
                else self._reverse(self.primary_direction)
            )
            is_even = col % 2 == 0

            for point_idx in range(points_per_column):
                if is_even:
                    if self.primary_direction == Direction.FORWARD:
                        x_pos = self.search_origin[0] + point_idx * self.grid_spacing
                    else:
                        x_pos = self.search_origin[0] - point_idx * self.grid_spacing
                else:
                    rem = points_per_column - point_idx - 1
                    if self.primary_direction == Direction.FORWARD:
                        x_pos = self.search_origin[0] + rem * self.grid_spacing
                    else:
                        x_pos = self.search_origin[0] - rem * self.grid_spacing

                if (
                    x_pos <= self.search_origin[0] + self.search_height
                    and abs(y_pos - self.search_origin[1]) <= self.search_width
                ):
                    waypoints.append(
                        {
                            "x": x_pos,
                            "y": y_pos,
                            "column": col,
                            "point_in_column": point_idx,
                            "direction": direction.value,
                            "index": global_index,
                            "visited": False,
                        }
                    )
                    global_index += 1

        return waypoints

    def _row_pattern(self) -> List[Dict]:
        waypoints: List[Dict] = []
        num_rows = max(1, int(math.ceil(self.search_height / self.grid_spacing)))
        points_per_row = (
            max(1, int(math.ceil(self.search_width / self.grid_spacing))) + 1
        )
        global_index = 0

        for row in range(num_rows):
            if self.transition_direction == Direction.FORWARD:
                x_pos = self.search_origin[0] + row * self.grid_spacing
            else:
                x_pos = (
                    self.search_origin[0]
                    + (num_rows - 1 - row) * self.grid_spacing
                )

            direction = (
                self.primary_direction
                if row % 2 == 0
                else self._reverse(self.primary_direction)
            )

            for point_idx in range(points_per_row):
                if direction == Direction.RIGHT:
                    y_pos = self.search_origin[1] - point_idx * self.grid_spacing
                else:
                    y_pos = self.search_origin[1] + point_idx * self.grid_spacing

                if (
                    x_pos <= self.search_origin[0] + self.search_height
                    and abs(y_pos - self.search_origin[1]) <= self.search_width
                ):
                    waypoints.append(
                        {
                            "x": x_pos,
                            "y": y_pos,
                            "row": row,
                            "point_in_row": point_idx,
                            "direction": direction.value,
                            "index": global_index,
                            "visited": False,
                        }
                    )
                    global_index += 1

        return waypoints

    def get_next_waypoint(self) -> Optional[Dict]:
        while self._current_index < len(self._waypoints):
            wp = self._waypoints[self._current_index]
            if not wp["visited"]:
                return wp
            self._current_index += 1
        return None

    def mark_waypoint_visited(self, waypoint_index: int) -> None:
        if 0 <= waypoint_index < len(self._waypoints):
            self._waypoints[waypoint_index]["visited"] = True
            self._visited.add(waypoint_index)

    def advance_to_next(self) -> None:
        self._current_index += 1

    def num_waypoints(self) -> int:
        return len(self._waypoints)

    def num_visited(self) -> int:
        return len(self._visited)

    def get_grid_bounds(self) -> Dict[str, float]:
        if not self._waypoints:
            return {"min_x": 0.0, "max_x": 0.0, "min_y": 0.0, "max_y": 0.0}
        xs = [wp["x"] for wp in self._waypoints]
        ys = [wp["y"] for wp in self._waypoints]
        return {
            "min_x": min(xs),
            "max_x": max(xs),
            "min_y": min(ys),
            "max_y": max(ys),
        }
