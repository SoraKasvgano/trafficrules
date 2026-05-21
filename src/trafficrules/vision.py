from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol


BBox = tuple[float, float, float, float]


@dataclass(slots=True)
class Detection:
    label: str
    confidence: float
    bbox_xyxy: BBox
    track_id: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FrameAnalysis:
    frame_index: int
    timestamp_ms: int
    detections: list[Detection] = field(default_factory=list)
    observations: dict[str, Any] = field(default_factory=dict)
    model_versions: dict[str, str] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)


class FrameAnalyzer(Protocol):
    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        """分析单帧，返回检测结果和规则可消费的观测值。"""


class NullAnalyzer:
    version = "null-analyzer"

    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            model_versions={"analyzer": self.version},
        )


class UltralyticsYoloAnalyzer:
    """Ultralytics YOLO 适配器。

    该类只负责把模型输出转换为项目内部的 Detection 结构，不直接做违法定性。
    """

    def __init__(self, model_path: str, confidence: float = 0.35, device: str | None = None) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("未安装 ultralytics，请先安装 vision 依赖或改用 RKNN/ONNX 适配器。") from exc

        self.model_path = model_path
        self.confidence = confidence
        self.device = device
        self.model = YOLO(model_path)

    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        started = perf_counter()
        result = self.model.predict(frame, conf=self.confidence, device=self.device, verbose=False)[0]
        elapsed_ms = (perf_counter() - started) * 1000
        names = result.names
        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls.item())
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                detections.append(
                    Detection(
                        label=str(names.get(cls_id, cls_id)),
                        confidence=confidence,
                        bbox_xyxy=(x1, y1, x2, y2),
                    )
                )

        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=detections,
            model_versions={"vehicle_detector": self.model_path},
            timings_ms={"vehicle_detector": elapsed_ms},
        )
