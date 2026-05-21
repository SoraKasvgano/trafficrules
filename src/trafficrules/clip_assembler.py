from __future__ import annotations

from dataclasses import dataclass

from .multi_object import VehicleEventCandidate
from .video import ClipFrames, VideoFrame, VideoRingBuffer


@dataclass(slots=True)
class PendingEvidenceClip:
    candidate: VehicleEventCandidate
    frames: list[VideoFrame]
    trigger_index: int


@dataclass(slots=True)
class ReadyEvidenceClip:
    candidate: VehicleEventCandidate
    clip: ClipFrames


class EvidenceClipAssembler:
    """为自动触发事件装配前后视频片段。

    事件触发时先保留触发点之前的环形缓存帧，之后继续收集若干秒后置帧；
    后置窗口满足后再导出 ClipFrames，供 OpenCVClipExporter 生成三图和视频。
    """

    def __init__(self, before_seconds: float, after_seconds: float, fps_hint: float = 25.0) -> None:
        self.after_ms = int(after_seconds * 1000)
        self.ring_buffer = VideoRingBuffer(seconds=before_seconds, fps_hint=fps_hint)
        self.pending: list[PendingEvidenceClip] = []

    def add_frame(self, frame: VideoFrame) -> list[ReadyEvidenceClip]:
        self.ring_buffer.add(frame)
        for pending in self.pending:
            if not pending.frames or pending.frames[-1].index != frame.index:
                pending.frames.append(frame)
        return self.collect_ready(frame.timestamp_ms)

    def submit_candidate(self, candidate: VehicleEventCandidate) -> None:
        frames = self.ring_buffer.frames()
        if not frames:
            raise RuntimeError("没有可用于事件证据的缓存帧")
        trigger_index = _closest_frame_index(frames, candidate.trigger_timestamp_ms)
        self.pending.append(
            PendingEvidenceClip(
                candidate=candidate,
                frames=list(frames),
                trigger_index=trigger_index,
            )
        )

    def collect_ready(self, timestamp_ms: int) -> list[ReadyEvidenceClip]:
        ready: list[ReadyEvidenceClip] = []
        waiting: list[PendingEvidenceClip] = []
        for pending in self.pending:
            if timestamp_ms - pending.candidate.trigger_timestamp_ms >= self.after_ms:
                ready.append(
                    ReadyEvidenceClip(
                        candidate=pending.candidate,
                        clip=ClipFrames(
                            frames=pending.frames,
                            trigger_index=pending.trigger_index,
                            fps=self.ring_buffer.fps_hint,
                        ),
                    )
                )
            else:
                waiting.append(pending)
        self.pending = waiting
        return ready

    def flush(self) -> list[ReadyEvidenceClip]:
        ready = [
            ReadyEvidenceClip(
                candidate=pending.candidate,
                clip=ClipFrames(
                    frames=pending.frames,
                    trigger_index=pending.trigger_index,
                    fps=self.ring_buffer.fps_hint,
                ),
            )
            for pending in self.pending
        ]
        self.pending = []
        return ready


def _closest_frame_index(frames: list[VideoFrame], timestamp_ms: int) -> int:
    return min(range(len(frames)), key=lambda index: abs(frames[index].timestamp_ms - timestamp_ms))

