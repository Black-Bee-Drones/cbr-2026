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


@dataclass
class Waypoint(TypedDict, total=False):
    x: float
    y: float
    index: int
    visited: bool
    column: int
    row: int
