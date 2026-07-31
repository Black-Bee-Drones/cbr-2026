from __future__ import annotations

from typing import List, Tuple, TypedDict, Union

Point2 = Tuple[float, float]
XY = Tuple[float, float]
XYZ = Tuple[float, float, float]


class VisitedBase(TypedDict):
    x: float
    y: float
    z: float
    timestamp: float


class IgnoredBase(TypedDict):
    x: float
    y: float
    timestamp: float


class Waypoint(TypedDict, total=False):
    x: float
    y: float
    index: int
    direction: str
    visited: bool
    column: int
    point_in_column: int
    row: int
    point_in_row: int


class DetectionDict(TypedDict, total=False):
    center: Point2
    confidence: float
    class_id: int
    bbox: Union[Tuple[float, float, float, float], List[float]]
    area: int
    estimated_position: XY
