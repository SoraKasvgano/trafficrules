from __future__ import annotations

import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .event_archive import DEFAULT_ASSET_NAMES


@dataclass(slots=True)
class VideoFrame:
    index: int
    timestamp_ms: int
    image: Any
    analysis: Any | None = None


@dataclass(slots=True)
class ClipFrames:
    frames: list[VideoFrame]
    trigger_index: int
    fps: float

    @property
    def trigger_frame(self) -> VideoFrame:
        return self.frames[self.trigger_index]


class VideoRingBuffer:
    def __init__(self, seconds: float, fps_hint: float = 25.0) -> None:
        if seconds <= 0:
            raise ValueError("环形缓存秒数必须大于 0")
        self.seconds = seconds
        self.fps_hint = fps_hint
        self._frames: deque[VideoFrame] = deque()
        self._max_age_ms = int(seconds * 1000)
        self._max_frames = max(1, int(seconds * fps_hint * 2))

    def add(self, frame: VideoFrame) -> None:
        self._frames.append(frame)
        self._trim(frame.timestamp_ms)

    def frames(self) -> list[VideoFrame]:
        return list(self._frames)

    def _trim(self, newest_timestamp_ms: int) -> None:
        while self._frames and newest_timestamp_ms - self._frames[0].timestamp_ms > self._max_age_ms:
            self._frames.popleft()
        while len(self._frames) > self._max_frames:
            self._frames.popleft()


class OpenCVVideoSource:
    def __init__(self, source: str | int, default_fps: float = 25.0) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("未安装 opencv-python，无法读取摄像头或视频文件。") from exc

        self.cv2 = cv2
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"无法打开视频源：{source}")

        fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0)
        self.fps = fps if fps > 1 else default_fps
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    def __iter__(self) -> Iterable[VideoFrame]:
        frame_index = 0
        while True:
            ok, image = self.capture.read()
            if not ok:
                break
            timestamp_ms = int(frame_index * 1000 / self.fps)
            yield VideoFrame(index=frame_index, timestamp_ms=timestamp_ms, image=image)
            frame_index += 1

    def close(self) -> None:
        self.capture.release()


class OpenCVClipExporter:
    def __init__(self, fps: float, codec: str = "mp4v", preview_width: int = 960) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("未安装 opencv-python，无法导出视频证据。") from exc

        self.cv2 = cv2
        self.fps = fps
        self.codec = codec
        self.preview_width = preview_width

    def export(
        self,
        clip: ClipFrames,
        behavior_tags: list[str],
        plate: str,
        output_dir: str | Path | None = None,
    ) -> dict[str, Path]:
        output_root = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="trafficrules_assets_"))
        output_root.mkdir(parents=True, exist_ok=True)

        trigger = clip.trigger_frame
        before = clip.frames[0]
        after = clip.frames[-1]

        image_paths = {
            "img_before": output_root / DEFAULT_ASSET_NAMES["img_before"],
            "img_trigger": output_root / DEFAULT_ASSET_NAMES["img_trigger"],
            "img_after": output_root / DEFAULT_ASSET_NAMES["img_after"],
        }
        self.cv2.imwrite(str(image_paths["img_before"]), before.image)
        self.cv2.imwrite(str(image_paths["img_trigger"]), trigger.image)
        self.cv2.imwrite(str(image_paths["img_after"]), after.image)

        raw_path = output_root / DEFAULT_ASSET_NAMES["raw_video"]
        annotated_path = output_root / DEFAULT_ASSET_NAMES["annotated_video"]
        self._write_video(raw_path, [frame.image for frame in clip.frames])
        self._write_video(
            annotated_path,
            [self._annotate_frame(frame, plate, behavior_tags) for frame in clip.frames],
            preview=True,
        )

        return {
            **image_paths,
            "raw_video": raw_path,
            "annotated_video": annotated_path,
        }

    def _write_video(self, path: Path, images: list[Any], preview: bool = False) -> None:
        if not images:
            raise ValueError("没有可导出的视频帧")

        first = self._resize_preview(images[0]) if preview else images[0]
        height, width = first.shape[:2]
        fourcc = self.cv2.VideoWriter_fourcc(*self.codec)
        writer = self.cv2.VideoWriter(str(path), fourcc, self.fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"无法创建视频文件：{path}")

        try:
            for image in images:
                frame = self._resize_preview(image) if preview else image
                writer.write(frame)
        finally:
            writer.release()

    def _resize_preview(self, image: Any) -> Any:
        height, width = image.shape[:2]
        if width <= self.preview_width:
            return image
        ratio = self.preview_width / width
        target_size = (self.preview_width, max(1, int(height * ratio)))
        return self.cv2.resize(image, target_size)

    def _annotate_frame(self, frame: VideoFrame, plate: str, behavior_tags: list[str]) -> Any:
        image = frame.image.copy()
        timestamp_ms = frame.timestamp_ms
        text = f"{plate} | {','.join(behavior_tags)} | {timestamp_ms / 1000:.1f}s"
        self.cv2.rectangle(image, (0, 0), (min(image.shape[1], 1200), 42), (0, 0, 0), -1)
        self.cv2.putText(image, text, (12, 28), self.cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        # 人工复核时最怕多车混淆；这里把每帧 track_id、类别和车牌一起画出来。
        analysis = frame.analysis
        if analysis is None:
            return image
        for detection in getattr(analysis, "detections", []):
            x1, y1, x2, y2 = [int(round(value)) for value in detection.bbox_xyxy]
            color = (0, 180, 255) if detection.label.lower() in {"car", "truck", "bus", "van", "vehicle"} else (80, 220, 80)
            self.cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            track = f"#{detection.track_id}" if detection.track_id is not None else "#?"
            det_plate = detection.attributes.get("plate") or ""
            label = f"{track} {detection.label} {detection.confidence:.2f} {det_plate}".strip()
            self.cv2.putText(
                image,
                label,
                (max(0, x1), max(18, y1 - 6)),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        return image


def collect_manual_trigger_clip(
    frames: Iterable[VideoFrame],
    fps: float,
    trigger_second: float,
    before_seconds: float,
    after_seconds: float,
) -> ClipFrames:
    trigger_ms = int(trigger_second * 1000)
    after_ms = int(after_seconds * 1000)
    before_buffer = VideoRingBuffer(before_seconds, fps)
    collected: list[VideoFrame] | None = None
    trigger_position = -1

    for frame in frames:
        if collected is None:
            before_buffer.add(frame)
            if frame.timestamp_ms >= trigger_ms:
                collected = before_buffer.frames()
                trigger_position = len(collected) - 1
        else:
            collected.append(frame)
            if frame.timestamp_ms >= trigger_ms + after_ms:
                break

    if collected is None or trigger_position < 0:
        raise RuntimeError("视频结束前没有到达触发时间，请调小 --trigger-second。")

    return ClipFrames(frames=collected, trigger_index=trigger_position, fps=fps)
