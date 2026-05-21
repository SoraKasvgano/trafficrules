from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .road_geometry import LineSegment, Point, bbox_bottom_center, crosses_line, dot, movement_vector, normalized, vector_length
from .vision import Detection, FrameAnalysis


class FrameObservationBuilder(Protocol):
    def update(self, analysis: FrameAnalysis) -> FrameAnalysis:
        """根据当前帧检测结果补充观测值。"""


@dataclass(slots=True)
class RoadScene:
    solid_lines: list[LineSegment] = field(default_factory=list)
    stop_lines: list[LineSegment] = field(default_factory=list)
    red_light_active: bool = False
    expected_traffic_vector: tuple[float, float] | None = None


@dataclass(slots=True)
class TrackMotionState:
    track_id: int
    last_point: Point
    last_timestamp_ms: int


class RoadSceneObserver:
    """把轨迹和道路语义转换为规则引擎可消费的观测值。"""

    def __init__(
        self,
        scene: RoadScene,
        min_movement_px: float = 2.0,
        wrong_way_confidence: float = 0.75,
    ) -> None:
        self.scene = scene
        self.min_movement_px = min_movement_px
        self.wrong_way_confidence = wrong_way_confidence
        self._tracks: dict[int, TrackMotionState] = {}

    def update(self, analysis: FrameAnalysis) -> FrameAnalysis:
        for detection in analysis.detections:
            if detection.track_id is None:
                continue
            observations = self._observations_for_detection(detection, analysis.timestamp_ms)
            if not observations:
                continue
            detection.attributes.setdefault("observations", {}).update(observations)
            track_observations = analysis.observations.setdefault("tracks", {})
            track_observations.setdefault(detection.track_id, {}).update(observations)
        return analysis

    def _observations_for_detection(self, detection: Detection, timestamp_ms: int) -> dict:
        point = bbox_bottom_center(detection.bbox_xyxy)
        track_id = int(detection.track_id)
        previous = self._tracks.get(track_id)
        self._tracks[track_id] = TrackMotionState(
            track_id=track_id,
            last_point=point,
            last_timestamp_ms=timestamp_ms,
        )
        if previous is None:
            return {}

        vector = movement_vector(previous.last_point, point)
        if vector_length(vector) < self.min_movement_px:
            return {}

        observations = {}
        crossed_solid = any(crosses_line(previous.last_point, point, line) for line in self.scene.solid_lines)
        if crossed_solid:
            observations["crossed_solid_line"] = {
                "active": True,
                "confidence": 0.78,
                "previous_point": _point_to_dict(previous.last_point),
                "current_point": _point_to_dict(point),
            }

        crossed_stop = any(crosses_line(previous.last_point, point, line) for line in self.scene.stop_lines)
        if crossed_stop and self.scene.red_light_active:
            observations["red_light_crossing"] = {
                "active": True,
                "confidence": 0.8,
                "previous_point": _point_to_dict(previous.last_point),
                "current_point": _point_to_dict(point),
            }

        if self.scene.expected_traffic_vector is not None:
            expected = normalized(self.scene.expected_traffic_vector)
            moved = normalized(vector)
            if dot(moved, expected) < -0.45:
                observations["wrong_way"] = {
                    "active": True,
                    "confidence": self.wrong_way_confidence,
                    "movement_vector": vector,
                    "expected_traffic_vector": self.scene.expected_traffic_vector,
                }

        return observations


def _point_to_dict(point: Point) -> dict[str, float]:
    return {"x": point.x, "y": point.y}
