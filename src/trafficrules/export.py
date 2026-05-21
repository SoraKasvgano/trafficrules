from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class YoloExportResult:
    output: Path


def export_yolo_model(
    model_path: str | Path,
    export_format: str = "onnx",
    image_size: int = 640,
    device: str | None = None,
    half: bool = False,
    simplify: bool = True,
    name: str | None = None,
) -> YoloExportResult:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("未安装 ultralytics，无法导出 YOLO 模型。") from exc

    model = YOLO(str(model_path))
    output = model.export(
        format=export_format,
        imgsz=image_size,
        device=device,
        half=half,
        simplify=simplify,
        name=name,
    )
    return YoloExportResult(output=Path(output))

