from __future__ import annotations

from dataclasses import dataclass, field

from .behavior_observer import FrameObservationBuilder
from .multi_object import MultiVehicleEventManager, VehicleEventCandidate
from .tracking import SimpleIoUTracker
from .video import VideoFrame, VideoRingBuffer
from .vision import FrameAnalysis, FrameAnalyzer


@dataclass(slots=True)
class StreamingResult:
    analysis: FrameAnalysis
    events: list[VehicleEventCandidate] = field(default_factory=list)


class StreamingProcessor:
    """实时处理协调器。

    单帧只调用一次分析器；分析器输出多个检测框后，由跟踪器分配 track_id，
    再交给 MultiVehicleEventManager 按车辆独立触发事件。
    """

    def __init__(
        self,
        analyzer: FrameAnalyzer,
        event_manager: MultiVehicleEventManager,
        tracker: SimpleIoUTracker | None = None,
        ring_buffer: VideoRingBuffer | None = None,
        observers: list[FrameObservationBuilder] | None = None,
    ) -> None:
        self.analyzer = analyzer
        self.event_manager = event_manager
        self.tracker = tracker or SimpleIoUTracker()
        self.ring_buffer = ring_buffer
        self.observers = observers or []

    def process_frame(self, frame: VideoFrame) -> StreamingResult:
        if self.ring_buffer is not None:
            self.ring_buffer.add(frame)

        analysis = self.analyzer.analyze(
            frame=frame.image,
            frame_index=frame.index,
            timestamp_ms=frame.timestamp_ms,
        )
        analysis.detections = self.tracker.update(analysis.detections, frame.index)
        for observer in self.observers:
            analysis = observer.update(analysis)
        frame.analysis = analysis
        events = self.event_manager.update(analysis)
        return StreamingResult(analysis=analysis, events=events)
