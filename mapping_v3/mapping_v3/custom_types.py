from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

Point2 = tuple[float, float]
XY = tuple[float, float]
XYZ = tuple[float, float, float]


@dataclass
class VisitedBase(TypedDict):
    x: float
    y: float
    z: float
    timestamp: float

@dataclass(frozen=True)
class TakeoffPose:
    """Drone pose in the takeoff frame (x forward, y left, yaw CCW)."""

    x: float
    y: float
    yaw: float

    @property
    def xy(self) -> XY:
        return (self.x, self.y)


@dataclass
class Waypoint(TypedDict, total=False):
    x: float
    y: float
    index: int
    visited: bool
    column: int
    row: int

class DetectionDict(TypedDict, total=False):
    center: Point2
    confidence: float
    class_id: int
    bbox: Union[Tuple[float, float, float, float], List[float]]
    area: int
    estimated_position: XY
    
