from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AppConfig
from .event_archive import EventArchive
from .multi_object import MultiVehicleEventManager, VehicleEventCandidate
from .recorder import EvidenceRecorder
from .tracking import SimpleIoUTracker
from .violation_catalog import ViolationCatalog
from .vision import Detection, FrameAnalysis


@dataclass(slots=True)
class ReplayResult:
    frames: int = 0
    candidates: list[VehicleEventCandidate] = field(default_factory=list)
    event_dirs: list[Path] = field(default_factory=list)


def load_analysis_replay(path: str | Path) -> tuple[list[FrameAnalysis], dict[str, str]]:
    replay_path = Path(path)
    with replay_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    model_versions = {str(key): str(value) for key, value in raw.get("model_versions", {}).items()}
    frames = [_frame_from_dict(item, model_versions) for item in raw.get("frames", [])]
    return frames, model_versions


def run_analysis_replay(
    path: str | Path,
    config: AppConfig,
    catalog: ViolationCatalog,
) -> ReplayResult:
    frames, model_versions = load_analysis_replay(path)
    manager = MultiVehicleEventManager(catalog=catalog)
    tracker = SimpleIoUTracker()
    recorder = EvidenceRecorder(
        catalog=catalog,
        archive=EventArchive(root=config.storage.events_dir, hash_algorithm=config.storage.hash_algorithm),
    )
    result = ReplayResult(frames=len(frames))

    for analysis in frames:
        if any(detection.track_id is None for detection in analysis.detections):
            analysis.detections = tracker.update(analysis.detections, analysis.frame_index)
        candidates = manager.update(analysis)
        result.candidates.extend(candidates)
        for candidate in candidates:
            archive_result = recorder.record_candidate(
                candidate,
                model_versions={**model_versions, **analysis.model_versions},
                source={
                    "type": "analysis_replay",
                    "path": str(path),
                    "frame_index": analysis.frame_index,
                    "timestamp_ms": analysis.timestamp_ms,
                },
            )
            result.event_dirs.append(archive_result.event_dir)

    return result


def _frame_from_dict(item: dict[str, Any], inherited_model_versions: dict[str, str]) -> FrameAnalysis:
    detections = [_detection_from_dict(value) for value in item.get("detections", [])]
    model_versions = dict(inherited_model_versions)
    model_versions.update({str(key): str(value) for key, value in item.get("model_versions", {}).items()})
    return FrameAnalysis(
        frame_index=int(item["frame_index"]),
        timestamp_ms=int(item["timestamp_ms"]),
        detections=detections,
        observations=dict(item.get("observations", {})),
        model_versions=model_versions,
        timings_ms={str(key): float(value) for key, value in item.get("timings_ms", {}).items()},
    )


def _detection_from_dict(item: dict[str, Any]) -> Detection:
    track_id_raw = item.get("track_id")
    track_id = None if track_id_raw is None else int(track_id_raw)
    return Detection(
        label=str(item["label"]),
        confidence=float(item.get("confidence", 1.0)),
        bbox_xyxy=tuple(float(value) for value in item["bbox_xyxy"]),  # type: ignore[arg-type]
        track_id=track_id,
        attributes=dict(item.get("attributes", {})),
    )
