from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(slots=True)
class PlateResult:
    text: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float] | None = None


class PlateReader(Protocol):
    def read_plate(self, image: Any) -> PlateResult:
        """读取车牌文字。"""


class UnknownPlateReader:
    def read_plate(self, image: Any) -> PlateResult:
        return PlateResult(text="UNKNOWN", confidence=0.0)


class FixedPlateReader:
    def __init__(self, plate: str, confidence: float = 1.0) -> None:
        self.plate = plate
        self.confidence = confidence

    def read_plate(self, image: Any) -> PlateResult:
        return PlateResult(text=self.plate, confidence=self.confidence)


class HyperLPR3PlateReader:
    """HyperLPR3 可选适配器。

    该适配器用于 PC 侧快速验证中文车牌识别，不作为 RK3588 最终部署方案。
    RK3588 部署优先使用自训车牌检测/OCR 模型并转换为 RKNN。
    """

    def __init__(self) -> None:
        try:
            from hyperlpr3 import LicensePlateCatcher
        except ImportError as exc:
            raise RuntimeError("未安装 hyperlpr3，无法使用 HyperLPR3 车牌识别后端。") from exc

        self._catcher = LicensePlateCatcher()

    def read_plate(self, image: Any) -> PlateResult:
        results = self._catcher(image)
        if not results:
            return PlateResult(text="UNKNOWN", confidence=0.0)

        best = max(results, key=_hyperlpr_confidence)
        text, confidence, bbox = _parse_hyperlpr_result(best)
        return PlateResult(text=text, confidence=confidence, bbox_xyxy=bbox)


def read_plate_from_file(path: str | Path, reader: PlateReader) -> PlateResult:
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"无法读取图片：{path}")
    return reader.read_plate(image)


def _hyperlpr_confidence(result: Any) -> float:
    try:
        return float(result[1])
    except Exception:
        if isinstance(result, dict):
            return float(result.get("conf", result.get("confidence", 0.0)))
        return 0.0


def _parse_hyperlpr_result(result: Any) -> tuple[str, float, tuple[float, float, float, float] | None]:
    if isinstance(result, dict):
        text = str(result.get("code", result.get("plate", result.get("text", "UNKNOWN"))))
        confidence = float(result.get("conf", result.get("confidence", 0.0)))
        box = result.get("box")
    else:
        text = str(result[0]) if len(result) > 0 else "UNKNOWN"
        confidence = float(result[1]) if len(result) > 1 else 0.0
        box = _find_bbox_like(result[2:]) if len(result) > 2 else None

    bbox = None
    if _is_bbox_like(box):
        bbox = tuple(float(value) for value in box[:4])  # type: ignore[assignment]
    return text, confidence, bbox


def _find_bbox_like(values: Any) -> Any | None:
    for value in values:
        if _is_bbox_like(value):
            return value
    return None


def _is_bbox_like(value: Any) -> bool:
    try:
        return len(value) >= 4 and all(isinstance(item, (int, float)) for item in value[:4])
    except Exception:
        return False
