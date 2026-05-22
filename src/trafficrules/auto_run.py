from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .auto_processor import AutoEvidenceProcessor, AutoProcessingResult
from .behavior_observer import RoadScene, RoadSceneObserver
from .config import AppConfig
from .event_archive import EventArchive
from .plate import (
    HyperLPR3PlateReader,
    OnnxCtcPlateReader,
    PlateReader,
    RknnCtcPlateReader,
    TorchCtcPlateReader,
    UnknownPlateReader,
)
from .video import OpenCVClipExporter, OpenCVVideoSource, VideoFrame
from .violation_catalog import ViolationCatalog
from .vision import (
    CompositeFrameAnalyzer,
    FrameAnalyzer,
    LabelMappingAnalyzer,
    PlateAssociationAnalyzer,
    RknnYoloAnalyzer,
    UltralyticsYoloAnalyzer,
)


@dataclass(slots=True)
class AutoRunOptions:
    source: str | int
    vehicle_model: str | None = None
    road_model: str | None = None
    sign_model: str | None = None
    plate_model: str | None = None
    confidence: float = 0.35
    road_confidence: float | None = None
    sign_confidence: float | None = None
    plate_confidence: float | None = None
    device: str | None = None
    max_frames: int | None = None
    plate_reader: str = "unknown"
    ocr_model: str | None = None
    ocr_metadata: str | None = None
    ocr_device: str = "cpu"
    ocr_interval_frames: int = 5
    expected_traffic_vector: tuple[float, float] | None = None
    model_configs: dict[str, dict[str, Any]] | None = None


def run_auto_video(
    options: AutoRunOptions,
    config: AppConfig,
    catalog: ViolationCatalog,
) -> AutoProcessingResult:
    source = OpenCVVideoSource(options.source, default_fps=config.video.default_fps)
    try:
        analyzer = build_auto_analyzer(options)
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
            observers=[
                RoadSceneObserver(
                    RoadScene(expected_traffic_vector=options.expected_traffic_vector)
                )
            ],
            source={
                "type": "auto_video",
                "path": str(options.source),
                "models": _model_paths_for_source(options),
                "plate_reader": options.plate_reader,
            },
        )
        return processor.process_frames(_limited_frames(source, options.max_frames))
    finally:
        source.close()


def build_auto_analyzer(options: AutoRunOptions) -> FrameAnalyzer:
    validate_auto_run_options(options)
    analyzers: list[FrameAnalyzer] = [
        LabelMappingAnalyzer(
            _build_detection_analyzer(
                role="vehicle_detector",
                model_path=options.vehicle_model,
                confidence=options.confidence,
                device=options.device,
                model_configs=options.model_configs,
            )
        )
    ]
    if options.road_model:
        analyzers.append(
            LabelMappingAnalyzer(
                _build_detection_analyzer(
                    role="road_semantics",
                    model_path=options.road_model,
                    confidence=options.road_confidence or options.confidence,
                    device=options.device,
                    model_configs=options.model_configs,
                )
            )
        )
    if options.sign_model:
        analyzers.append(
            LabelMappingAnalyzer(
                _build_detection_analyzer(
                    role="traffic_sign_detector",
                    model_path=options.sign_model,
                    confidence=options.sign_confidence or options.confidence,
                    device=options.device,
                    model_configs=options.model_configs,
                )
            )
        )
    if options.plate_model:
        analyzers.append(
            LabelMappingAnalyzer(
                _build_detection_analyzer(
                    role="plate_detector",
                    model_path=options.plate_model,
                    confidence=options.plate_confidence or options.confidence,
                    device=options.device,
                    model_configs=options.model_configs,
                )
            )
        )

    composite: FrameAnalyzer = analyzers[0] if len(analyzers) == 1 else CompositeFrameAnalyzer(analyzers)
    return PlateAssociationAnalyzer(
        base=composite,
        plate_reader=_build_plate_reader(options),
        ocr_interval_frames=options.ocr_interval_frames,
    )


def validate_auto_run_options(options: AutoRunOptions) -> None:
    if not options.vehicle_model:
        raise ValueError("自动识别必须配置车辆检测模型，可传入 --vehicle-model 或在配置 models.vehicle_detector.path 中设置")
    if options.plate_reader in {"ctc-onnx", "ctc-torch", "ctc-rknn"} and not options.ocr_model:
        raise ValueError(f"使用 {options.plate_reader} 时必须传入 --ocr-model")
    if options.plate_reader == "ctc-rknn" and not options.ocr_metadata:
        raise ValueError("使用 ctc-rknn 时必须传入 --ocr-metadata，推荐使用 OCR ONNX 导出生成的 JSON")


def _build_plate_reader(options: AutoRunOptions) -> PlateReader | None:
    if options.plate_reader == "none":
        return None
    if options.plate_reader == "unknown":
        return UnknownPlateReader()
    if options.plate_reader == "hyperlpr3":
        return HyperLPR3PlateReader()
    if options.plate_reader == "ctc-onnx":
        return OnnxCtcPlateReader(options.ocr_model, metadata_path=options.ocr_metadata)
    if options.plate_reader == "ctc-torch":
        return TorchCtcPlateReader(options.ocr_model, device=options.ocr_device)
    if options.plate_reader == "ctc-rknn":
        return RknnCtcPlateReader(options.ocr_model, metadata_path=options.ocr_metadata)
    raise ValueError(f"未知车牌识别后端：{options.plate_reader}")


def _build_detection_analyzer(
    role: str,
    model_path: str,
    confidence: float,
    device: str | None,
    model_configs: dict[str, dict[str, Any]] | None,
) -> FrameAnalyzer:
    model_config = (model_configs or {}).get(role, {})
    if _is_rknn_model(model_path):
        return RknnYoloAnalyzer(
            model_path=model_path,
            confidence=confidence,
            role=role,
            input_size=model_config.get("input_size", 640),
            class_names=model_config.get("names") or model_config.get("class_names"),
            nms_iou=float(model_config.get("nms_iou", 0.45)),
            layout=str(model_config.get("layout", "nhwc")),
            normalize=str(model_config.get("normalize", "none")),
            box_format=str(model_config.get("box_format", "xywh")),
            output_format=str(model_config.get("output_format", "auto")),
        )
    return UltralyticsYoloAnalyzer(
        model_path=model_path,
        confidence=confidence,
        device=device,
        role=role,
    )


def _is_rknn_model(model_path: str | None) -> bool:
    if not model_path:
        return False
    path = Path(model_path)
    return path.suffix.lower() == ".rknn" or path.is_dir()


def _limited_frames(source: OpenCVVideoSource, max_frames: int | None):
    for index, frame in enumerate(source):
        if max_frames is not None and index >= max_frames:
            break
        yield frame


def _model_paths_for_source(options: AutoRunOptions) -> dict[str, str]:
    paths = {
        "vehicle_detector": options.vehicle_model,
        "road_semantics": options.road_model,
        "traffic_sign_detector": options.sign_model,
        "plate_detector": options.plate_model,
        "plate_ocr": options.ocr_model,
        "plate_ocr_metadata": options.ocr_metadata,
    }
    return {key: str(value) for key, value in paths.items() if value}
