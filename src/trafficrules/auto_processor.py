from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Protocol

from .behavior_observer import FrameObservationBuilder
from .clip_assembler import EvidenceClipAssembler, ReadyEvidenceClip
from .event_archive import ArchiveResult, EventArchive
from .multi_object import MultiVehicleEventManager, VehicleEventCandidate
from .recorder import EvidenceRecorder
from .realtime import StreamingProcessor
from .tracking import SimpleIoUTracker
from .video import ClipFrames, VideoFrame
from .violation_catalog import ViolationCatalog
from .vision import FrameAnalyzer


class EvidenceAssetExporter(Protocol):
    def export(
        self,
        clip: ClipFrames,
        behavior_tags: list[str],
        plate: str,
    ) -> Mapping[str, str | Path]:
        """把 ClipFrames 导出为图片/视频证据文件。"""


@dataclass(slots=True)
class AutoProcessingResult:
    frames: int = 0
    candidates: list[VehicleEventCandidate] = field(default_factory=list)
    archives: list[ArchiveResult] = field(default_factory=list)


class AutoEvidenceProcessor:
    """自动证据处理主循环。

    该类把实时推理、多目标事件、前后片段装配和归档串起来；
    具体视频源、模型和导出器都通过接口注入，便于替换为 RKNN/ONNX/测试桩。
    """

    def __init__(
        self,
        analyzer: FrameAnalyzer,
        catalog: ViolationCatalog,
        archive: EventArchive,
        before_seconds: float,
        after_seconds: float,
        fps_hint: float,
        exporter: EvidenceAssetExporter | None = None,
        observers: list[FrameObservationBuilder] | None = None,
        tracker: SimpleIoUTracker | None = None,
        source: dict | None = None,
    ) -> None:
        self.catalog = catalog
        self.exporter = exporter
        self.source = source or {"type": "auto_stream"}
        self.recorder = EvidenceRecorder(catalog=catalog, archive=archive)
        self.clip_assembler = EvidenceClipAssembler(
            before_seconds=before_seconds,
            after_seconds=after_seconds,
            fps_hint=fps_hint,
        )
        self.streaming = StreamingProcessor(
            analyzer=analyzer,
            event_manager=MultiVehicleEventManager(catalog=catalog),
            tracker=tracker,
            observers=observers,
        )

    def process_frames(self, frames: Iterable[VideoFrame]) -> AutoProcessingResult:
        result = AutoProcessingResult()
        for frame in frames:
            result.frames += 1
            ready_clips = self.clip_assembler.add_frame(frame)
            self._record_ready_clips(ready_clips, result)

            streaming_result = self.streaming.process_frame(frame)
            result.candidates.extend(streaming_result.events)
            for candidate in streaming_result.events:
                self.clip_assembler.submit_candidate(candidate)

        self._record_ready_clips(self.clip_assembler.flush(), result)
        return result

    def _record_ready_clips(
        self,
        ready_clips: list[ReadyEvidenceClip],
        result: AutoProcessingResult,
    ) -> None:
        for ready in ready_clips:
            assets = None
            if self.exporter is not None:
                assets = self.exporter.export(
                    clip=ready.clip,
                    behavior_tags=[behavior.tag for behavior in ready.candidate.behaviors],
                    plate=ready.candidate.plate,
                )
            archive = self.recorder.record_candidate(
                ready.candidate,
                assets=assets,
                model_versions=_model_versions_from_clip(ready.clip),
                source={
                    **self.source,
                    "clip": {
                        "frames": len(ready.clip.frames),
                        "trigger_frame_index": ready.clip.trigger_frame.index,
                        "trigger_timestamp_ms": ready.clip.trigger_frame.timestamp_ms,
                    },
                },
            )
            result.archives.append(archive)


def _model_versions_from_clip(clip: ClipFrames) -> dict[str, str]:
    versions: dict[str, str] = {}
    for frame in clip.frames:
        analysis = getattr(frame, "analysis", None)
        if analysis is not None:
            versions.update(getattr(analysis, "model_versions", {}))
    return versions
