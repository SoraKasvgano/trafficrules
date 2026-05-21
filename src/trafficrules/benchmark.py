from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from .multi_object import MultiVehicleEventManager
from .violation_catalog import ViolationCatalog
from .vision import Detection, FrameAnalysis


@dataclass(frozen=True, slots=True)
class MultiObjectBenchmarkResult:
    frames: int
    tracks: int
    events: int
    elapsed_ms: float
    frames_per_second: float
    avg_postprocess_ms: float


def benchmark_multi_object(
    catalog: ViolationCatalog,
    frames: int = 1000,
    tracks: int = 10,
) -> MultiObjectBenchmarkResult:
    manager = MultiVehicleEventManager(catalog=catalog, event_cooldown_seconds=60)
    event_count = 0
    started = perf_counter()

    for frame_index in range(frames):
        detections: list[Detection] = []
        for track_id in range(1, tracks + 1):
            observation_key = "crossed_solid_line" if track_id % 2 else "unsafe_lane_change"
            detections.append(
                Detection(
                    label="car",
                    confidence=0.9,
                    bbox_xyxy=(
                        10.0 * track_id,
                        20.0,
                        10.0 * track_id + 80.0,
                        120.0,
                    ),
                    track_id=track_id,
                    attributes={
                        "plate": f"TEST{track_id:03d}",
                        "plate_confidence": 0.9,
                        "observations": {
                            observation_key: {
                                "active": frame_index == 0,
                                "confidence": 0.85,
                            }
                        },
                    },
                )
            )
        analysis = FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=frame_index * 40,
            detections=detections,
        )
        event_count += len(manager.update(analysis))

    elapsed_ms = (perf_counter() - started) * 1000
    fps = frames / (elapsed_ms / 1000) if elapsed_ms > 0 else 0.0
    return MultiObjectBenchmarkResult(
        frames=frames,
        tracks=tracks,
        events=event_count,
        elapsed_ms=elapsed_ms,
        frames_per_second=fps,
        avg_postprocess_ms=elapsed_ms / frames if frames else 0.0,
    )

