from __future__ import annotations

from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class LineSegment:
    start: Point
    end: Point
    label: str = ""


def bbox_bottom_center(bbox_xyxy: tuple[float, float, float, float]) -> Point:
    x1, _, x2, y2 = bbox_xyxy
    return Point(x=(x1 + x2) / 2, y=y2)


def side_of_line(point: Point, line: LineSegment) -> float:
    return (line.end.x - line.start.x) * (point.y - line.start.y) - (
        line.end.y - line.start.y
    ) * (point.x - line.start.x)


def crosses_line(previous: Point, current: Point, line: LineSegment, epsilon: float = 1e-6) -> bool:
    previous_side = side_of_line(previous, line)
    current_side = side_of_line(current, line)
    if abs(previous_side) <= epsilon or abs(current_side) <= epsilon:
        return True
    return previous_side * current_side < 0


def movement_vector(previous: Point, current: Point) -> tuple[float, float]:
    return current.x - previous.x, current.y - previous.y


def vector_length(vector: tuple[float, float]) -> float:
    return hypot(vector[0], vector[1])


def dot(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]


def normalized(vector: tuple[float, float]) -> tuple[float, float]:
    length = vector_length(vector)
    if length == 0:
        return 0.0, 0.0
    return vector[0] / length, vector[1] / length

