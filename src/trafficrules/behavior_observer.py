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
    traffic_signs: list[dict] = field(default_factory=list)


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
        self._update_scene_from_detections(analysis.detections)
        analysis.observations.setdefault("road_scene", _scene_to_dict(self.scene))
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

    def _update_scene_from_detections(self, detections: list[Detection]) -> None:
        dynamic_solid_lines: list[LineSegment] = []
        dynamic_stop_lines: list[LineSegment] = []
        traffic_signs: list[dict] = []
        red_light_active = self.scene.red_light_active
        saw_traffic_light = False
        for detection in detections:
            label = detection.label.lower()
            if label in {"lane_line", "solid_line"}:
                dynamic_solid_lines.append(_line_from_bbox(detection.bbox_xyxy, label=label))
            elif label == "stop_line":
                dynamic_stop_lines.append(_line_from_bbox(detection.bbox_xyxy, label=label))
            elif label == "traffic_light_red":
                saw_traffic_light = True
                red_light_active = True
            elif label.startswith("traffic_light_"):
                saw_traffic_light = True
                red_light_active = False
            elif label.startswith("traffic_sign") or label.startswith("sign_"):
                traffic_signs.append(
                    {
                        "label": detection.label,
                        "kind": _traffic_sign_kind(label),
                        "confidence": detection.confidence,
                        "bbox_xyxy": detection.bbox_xyxy,
                        "original_label": detection.attributes.get("original_label"),
                    }
                )

        if dynamic_solid_lines:
            self.scene.solid_lines = dynamic_solid_lines
        if dynamic_stop_lines:
            self.scene.stop_lines = dynamic_stop_lines
        if saw_traffic_light:
            self.scene.red_light_active = red_light_active
        if traffic_signs:
            self.scene.traffic_signs = traffic_signs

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


def _line_from_bbox(bbox_xyxy: tuple[float, float, float, float], label: str) -> LineSegment:
    x1, y1, x2, y2 = bbox_xyxy
    width = abs(x2 - x1)
    height = abs(y2 - y1)
    if width >= height:
        y = (y1 + y2) / 2
        return LineSegment(Point(x1, y), Point(x2, y), label=label)
    x = (x1 + x2) / 2
    return LineSegment(Point(x, y1), Point(x, y2), label=label)


def _scene_to_dict(scene: RoadScene) -> dict:
    return {
        "solid_lines": [_line_to_dict(line) for line in scene.solid_lines],
        "stop_lines": [_line_to_dict(line) for line in scene.stop_lines],
        "red_light_active": scene.red_light_active,
        "expected_traffic_vector": scene.expected_traffic_vector,
        "traffic_signs": list(scene.traffic_signs),
    }


def _line_to_dict(line: LineSegment) -> dict:
    return {
        "start": _point_to_dict(line.start),
        "end": _point_to_dict(line.end),
        "label": line.label,
    }


def _traffic_sign_kind(label: str) -> str:
    if "speed_limit" in label:
        return "speed_limit"
    if "prohibition" in label:
        return "prohibition"
    if "warning" in label:
        return "warning"
    if "instruction" in label or "direction" in label:
        return "instruction"
    return "unknown"
