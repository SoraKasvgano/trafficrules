from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .domain import BehaviorCandidate, ViolationCode
from .rule_engine import RuleEngine
from .violation_catalog import ViolationCatalog
from .vision import Detection, FrameAnalysis


VEHICLE_LABELS = {"car", "truck", "bus", "van", "motorcycle", "vehicle", "车辆", "小汽车", "货车", "客车"}


@dataclass(slots=True)
class VehicleState:
    track_id: int
    first_seen_ms: int
    last_seen_ms: int
    plate: str = "UNKNOWN"
    plate_confidence: float = 0.0
    analyses: list[FrameAnalysis] = field(default_factory=list)
    last_event_ms_by_tag: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class VehicleEventCandidate:
    track_id: int
    plate: str
    plate_confidence: float
    trigger_timestamp_ms: int
    behaviors: list[BehaviorCandidate]
    violation_codes: list[ViolationCode]
    evidence: dict[str, Any] = field(default_factory=dict)


class MultiVehicleEventManager:
    """按 track_id 管理多车辆状态和疑似事件触发。

    YOLO/检测器对整帧执行一次，返回多个 Detection；本类负责把同一帧中的多辆车
    拆成独立轨迹窗口，分别运行规则引擎，避免把左车、右车、前车的行为混在一起。
    """

    def __init__(
        self,
        catalog: ViolationCatalog,
        rule_engine: RuleEngine | None = None,
        history_seconds: float = 10.0,
        event_cooldown_seconds: float = 15.0,
        stale_seconds: float = 3.0,
        vehicle_labels: set[str] | None = None,
    ) -> None:
        self.catalog = catalog
        self.rule_engine = rule_engine or RuleEngine()
        self.history_ms = int(history_seconds * 1000)
        self.event_cooldown_ms = int(event_cooldown_seconds * 1000)
        self.stale_ms = int(stale_seconds * 1000)
        self.vehicle_labels = vehicle_labels or VEHICLE_LABELS
        self.states: dict[int, VehicleState] = {}

    def update(self, analysis: FrameAnalysis) -> list[VehicleEventCandidate]:
        events: list[VehicleEventCandidate] = []
        seen_track_ids = {
            int(detection.track_id)
            for detection in analysis.detections
            if self._is_vehicle(detection) and detection.track_id is not None
        }

        for detection in analysis.detections:
            if not self._is_vehicle(detection) or detection.track_id is None:
                continue

            track_id = detection.track_id
            state = self._state_for(track_id, analysis.timestamp_ms)
            self._update_plate(state, detection)

            track_analysis = self._analysis_for_track(analysis, detection)
            state.analyses.append(track_analysis)
            state.last_seen_ms = analysis.timestamp_ms
            self._trim_history(state)

            behaviors = self.rule_engine.evaluate(state.analyses)
            eligible_behaviors = self._eligible_behaviors(state, behaviors, analysis.timestamp_ms)
            if not eligible_behaviors:
                continue

            for behavior in eligible_behaviors:
                state.last_event_ms_by_tag[behavior.tag] = analysis.timestamp_ms

            violation_codes = self.catalog.match_behavior_tags([behavior.tag for behavior in eligible_behaviors])
            events.append(
                VehicleEventCandidate(
                    track_id=track_id,
                    plate=state.plate,
                    plate_confidence=state.plate_confidence,
                    trigger_timestamp_ms=analysis.timestamp_ms,
                    behaviors=eligible_behaviors,
                    violation_codes=violation_codes,
                    evidence={
                        "track_id": track_id,
                        "frame_index": analysis.frame_index,
                        "bbox_xyxy": detection.bbox_xyxy,
                        "seen_tracks_in_frame": sorted(seen_track_ids),
                    },
                )
            )

        self._drop_stale(analysis.timestamp_ms)
        return events

    def active_track_ids(self) -> list[int]:
        return sorted(self.states)

    def _state_for(self, track_id: int, timestamp_ms: int) -> VehicleState:
        state = self.states.get(track_id)
        if state is None:
            state = VehicleState(track_id=track_id, first_seen_ms=timestamp_ms, last_seen_ms=timestamp_ms)
            self.states[track_id] = state
        return state

    def _is_vehicle(self, detection: Detection) -> bool:
        label = detection.label.lower()
        return detection.label in self.vehicle_labels or label in self.vehicle_labels

    def _update_plate(self, state: VehicleState, detection: Detection) -> None:
        plate = detection.attributes.get("plate") or detection.attributes.get("plate_text")
        confidence = float(detection.attributes.get("plate_confidence", 0.0))
        if plate and confidence >= state.plate_confidence:
            state.plate = str(plate)
            state.plate_confidence = confidence

    def _analysis_for_track(self, analysis: FrameAnalysis, detection: Detection) -> FrameAnalysis:
        observations = self._observations_for_track(analysis, detection)
        observations["track_id"] = detection.track_id
        observations["bbox_xyxy"] = detection.bbox_xyxy
        return FrameAnalysis(
            frame_index=analysis.frame_index,
            timestamp_ms=analysis.timestamp_ms,
            detections=[detection],
            observations=observations,
            model_versions=dict(analysis.model_versions),
            timings_ms=dict(analysis.timings_ms),
        )

    def _observations_for_track(self, analysis: FrameAnalysis, detection: Detection) -> dict[str, Any]:
        observations: dict[str, Any] = {}
        track_observations = analysis.observations.get("tracks", {})
        if detection.track_id is not None:
            observations.update(track_observations.get(detection.track_id, {}))
            observations.update(track_observations.get(str(detection.track_id), {}))

        detection_observations = detection.attributes.get("observations", {})
        if isinstance(detection_observations, dict):
            observations.update(detection_observations)
        return observations

    def _trim_history(self, state: VehicleState) -> None:
        cutoff = state.last_seen_ms - self.history_ms
        state.analyses = [analysis for analysis in state.analyses if analysis.timestamp_ms >= cutoff]

    def _eligible_behaviors(
        self,
        state: VehicleState,
        behaviors: list[BehaviorCandidate],
        timestamp_ms: int,
    ) -> list[BehaviorCandidate]:
        eligible: list[BehaviorCandidate] = []
        for behavior in behaviors:
            last_event_ms = state.last_event_ms_by_tag.get(behavior.tag)
            if last_event_ms is not None and timestamp_ms - last_event_ms < self.event_cooldown_ms:
                continue
            behavior.evidence["track_id"] = state.track_id
            eligible.append(behavior)
        return eligible

    def _drop_stale(self, timestamp_ms: int) -> None:
        stale_ids = [
            track_id
            for track_id, state in self.states.items()
            if timestamp_ms - state.last_seen_ms > self.stale_ms
        ]
        for track_id in stale_ids:
            del self.states[track_id]
