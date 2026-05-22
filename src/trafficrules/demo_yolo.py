from __future__ import annotations

from pathlib import Path

from .auto_processor import AutoEvidenceProcessor
from .config import AppConfig
from .event_archive import EventArchive
from .multi_object import VEHICLE_LABELS
from .plate import HyperLPR3PlateReader, PlateReader
from .video import OpenCVClipExporter, OpenCVVideoSource, VideoFrame
from .violation_catalog import ViolationCatalog
from .vision import FrameAnalysis, FrameAnalyzer, UltralyticsYoloAnalyzer


class DemoBehaviorAnalyzer:
    """真实 YOLO 检测 + 演示行为注入。

    用于先跑通端到端链路：真实模型负责找车，演示行为由命令参数指定。
    最终生产环境应改为 RoadSceneObserver/车道线/信号灯模型自动生成行为观测。
    """

    def __init__(
        self,
        base: FrameAnalyzer,
        behavior_tags: list[str],
        plate_prefix: str = "DEMO",
        plate_reader: PlateReader | None = None,
        behavior_confidence: float = 0.8,
        max_targets: int | None = None,
    ) -> None:
        self.base = base
        self.behavior_tags = behavior_tags
        self.plate_prefix = plate_prefix
        self.plate_reader = plate_reader
        self.behavior_confidence = behavior_confidence
        self.max_targets = max_targets

    def analyze(self, frame, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        analysis = self.base.analyze(frame, frame_index, timestamp_ms)
        targets = [
            detection
            for detection in analysis.detections
            if detection.label.lower() in VEHICLE_LABELS or detection.label in VEHICLE_LABELS
        ]
        if self.max_targets is not None:
            targets = targets[: self.max_targets]

        for index, detection in enumerate(targets, start=1):
            plate, plate_confidence = self._read_plate_or_demo(frame, detection.bbox_xyxy, index)
            detection.attributes.setdefault("plate", plate)
            detection.attributes.setdefault("plate_confidence", plate_confidence)
            observations = detection.attributes.setdefault("observations", {})
            for tag in self.behavior_tags:
                observation_key = _behavior_to_observation_key(tag)
                observations[observation_key] = {
                    "active": True,
                    "confidence": self.behavior_confidence,
                    "source": "demo_injection",
                }
        return analysis

    def _read_plate_or_demo(
        self,
        frame,
        bbox_xyxy: tuple[float, float, float, float],
        index: int,
    ) -> tuple[str, float]:
        fallback = (f"{self.plate_prefix}{index:03d}", 0.5)
        if self.plate_reader is None:
            return fallback

        crop = _crop_bbox(frame, bbox_xyxy)
        if crop is None:
            return fallback

        result = self.plate_reader.read_plate(crop)
        if result.text and result.text != "UNKNOWN" and result.confidence > 0:
            return result.text, result.confidence
        return fallback


def process_demo_image(
    image_path: str | Path,
    model_path: str,
    behavior_tags: list[str],
    config: AppConfig,
    catalog: ViolationCatalog,
    confidence: float = 0.35,
    device: str | None = None,
    plate_prefix: str = "DEMO",
    plate_reader_name: str = "demo",
    max_targets: int | None = 3,
) -> list[Path]:
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"无法读取图片：{image_path}")

    analyzer = DemoBehaviorAnalyzer(
        base=UltralyticsYoloAnalyzer(model_path=model_path, confidence=confidence, device=device),
        behavior_tags=behavior_tags,
        plate_prefix=plate_prefix,
        plate_reader=_build_plate_reader(plate_reader_name),
        max_targets=max_targets,
    )
    processor = AutoEvidenceProcessor(
        analyzer=analyzer,
        catalog=catalog,
        archive=EventArchive(config.storage.events_dir, config.storage.hash_algorithm),
        before_seconds=config.storage.clip_seconds_before,
        after_seconds=0,
        fps_hint=config.video.default_fps,
        exporter=OpenCVClipExporter(
            fps=config.video.default_fps,
            codec=config.video.codec,
            preview_width=config.video.preview_width,
        ),
        source={
            "type": "demo_yolo_image",
            "path": str(image_path),
            "model_path": model_path,
            "behavior_tags": behavior_tags,
            "plate_reader": plate_reader_name,
        },
    )
    result = processor.process_frames([VideoFrame(index=0, timestamp_ms=0, image=image)])
    return [archive.event_dir for archive in result.archives]


def process_demo_video(
    input_path: str | Path,
    model_path: str,
    behavior_tags: list[str],
    config: AppConfig,
    catalog: ViolationCatalog,
    confidence: float = 0.35,
    device: str | None = None,
    plate_prefix: str = "DEMO",
    plate_reader_name: str = "demo",
    max_targets: int | None = 3,
    max_frames: int | None = 120,
) -> list[Path]:
    source = OpenCVVideoSource(str(input_path), default_fps=config.video.default_fps)
    analyzer = DemoBehaviorAnalyzer(
        base=UltralyticsYoloAnalyzer(model_path=model_path, confidence=confidence, device=device),
        behavior_tags=behavior_tags,
        plate_prefix=plate_prefix,
        plate_reader=_build_plate_reader(plate_reader_name),
        max_targets=max_targets,
    )
    processor = AutoEvidenceProcessor(
        analyzer=analyzer,
        catalog=catalog,
        archive=EventArchive(config.storage.events_dir, config.storage.hash_algorithm),
        before_seconds=config.storage.clip_seconds_before,
        after_seconds=config.storage.clip_seconds_after,
        fps_hint=source.fps,
        exporter=OpenCVClipExporter(
            fps=source.fps,
            codec=config.video.codec,
            preview_width=config.video.preview_width,
        ),
        source={
            "type": "demo_yolo_video",
            "path": str(input_path),
            "model_path": model_path,
            "behavior_tags": behavior_tags,
            "plate_reader": plate_reader_name,
        },
    )

    try:
        result = processor.process_frames(_limited_frames(source, max_frames))
        return [archive.event_dir for archive in result.archives]
    finally:
        source.close()


def _behavior_to_observation_key(tag: str) -> str:
    if tag == "crossing_solid_line":
        return "crossed_solid_line"
    return tag


def _build_plate_reader(name: str) -> PlateReader | None:
    if name == "demo":
        return None
    if name == "hyperlpr3":
        return HyperLPR3PlateReader()
    raise ValueError(f"未知车牌识别后端：{name}")


def _limited_frames(source: OpenCVVideoSource, max_frames: int | None):
    for index, frame in enumerate(source):
        if max_frames is not None and index >= max_frames:
            break
        yield frame


def _crop_bbox(frame, bbox_xyxy: tuple[float, float, float, float]):
    try:
        height, width = frame.shape[:2]
    except Exception:
        return None

    x1, y1, x2, y2 = [int(round(value)) for value in bbox_xyxy]
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]
