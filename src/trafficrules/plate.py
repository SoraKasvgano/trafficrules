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


class TemplatePlateReader:
    """基于模板匹配的轻量 OCR smoke 后端。

    该后端只适合本项目合成 OCR 数据和接口联调，不适合真实道路中文车牌。
    真实部署应使用本项目 CTC OCR 或 LPRNet 等轻量模型并导出 RKNN。
    """

    def __init__(
        self,
        charset: str = "123456789ABCDEFGHJKLMNPRTUVWY",
        plate_length: int = 6,
        char_width: int = 24,
        char_height: int = 32,
    ) -> None:
        self.charset = charset
        self.plate_length = plate_length
        self.char_width = char_width
        self.char_height = char_height
        self._templates: dict[str, Any] | None = None

    def read_plate(self, image: Any) -> PlateResult:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("模板 OCR 需要 opencv-python 和 numpy。") from exc

        templates = self._templates
        if templates is None:
            templates = self._build_templates(cv2, np)
            self._templates = templates

        gray = _to_gray(cv2, image)
        binary = _binary_plate(cv2, gray)
        segments = _split_fixed_segments(cv2, binary, self.plate_length, self.char_width, self.char_height)
        chars: list[str] = []
        scores: list[float] = []
        for segment in segments:
            char, score = _match_template(segment, templates)
            chars.append(char)
            scores.append(score)
        confidence = sum(scores) / len(scores) if scores else 0.0
        return PlateResult(text="".join(chars) if chars else "UNKNOWN", confidence=confidence)

    def _build_templates(self, cv2, np) -> dict[str, Any]:
        templates = {}
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = self.char_height / 34
        thickness = max(1, round(self.char_height / 22))
        for char in self.charset:
            canvas = np.zeros((self.char_height, self.char_width), dtype=np.uint8)
            (tw, th), baseline = cv2.getTextSize(char, font, font_scale, thickness)
            x = max(0, (self.char_width - tw) // 2)
            y = max(th, (self.char_height + th) // 2 - baseline // 2)
            cv2.putText(canvas, char, (x, y), font, font_scale, 255, thickness, cv2.LINE_AA)
            _, canvas = cv2.threshold(canvas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            templates[char] = canvas
        return templates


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


class TorchCtcPlateReader:
    """自训轻量 CTC OCR 的 PyTorch 推理后端。

    该后端用于 PC/开发板 CPU 侧验证；RK3588 最终部署建议使用导出的 ONNX 转 RKNN。
    """

    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        self.model_path = Path(model_path)
        self.device = device

    def read_plate(self, image: Any) -> PlateResult:
        from .ocr_training import predict_with_torch_ocr

        result = predict_with_torch_ocr(self.model_path, image, device=self.device)
        return PlateResult(text=result.text, confidence=result.confidence)


class OnnxCtcPlateReader:
    """自训轻量 CTC OCR 的 ONNX Runtime 推理后端。"""

    def __init__(self, model_path: str | Path, metadata_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path) if metadata_path else None

    def read_plate(self, image: Any) -> PlateResult:
        from .ocr_training import predict_with_onnx_ocr

        result = predict_with_onnx_ocr(self.model_path, image, metadata_path=self.metadata_path)
        return PlateResult(text=result.text, confidence=result.confidence)


class RknnCtcPlateReader:
    """自训轻量 CTC OCR 的 RKNNLite 推理后端。"""

    def __init__(self, model_path: str | Path, metadata_path: str | Path, runtime: Any | None = None) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self._rknn = runtime
        self._owns_runtime = runtime is None
        self._metadata: dict[str, Any] | None = None

    def read_plate(self, image: Any) -> PlateResult:
        from .ocr_training import ctc_greedy_decode, load_ocr_charset, load_ocr_onnx_metadata, preprocess_ocr_image

        metadata = self._load_metadata(load_ocr_onnx_metadata, load_ocr_charset)
        array = preprocess_ocr_image(
            image,
            image_width=int(metadata["image_width"]),
            image_height=int(metadata["image_height"]),
        )
        outputs = self._runtime().inference(inputs=[array])
        if not outputs:
            return PlateResult(text="UNKNOWN", confidence=0.0)
        text, confidence = ctc_greedy_decode(outputs[0], str(metadata["charset"]), int(metadata.get("blank_index", 0)))
        return PlateResult(text=text or "UNKNOWN", confidence=confidence)

    def close(self) -> None:
        if self._rknn is not None and self._owns_runtime:
            self._rknn.release()
            self._rknn = None

    def _load_metadata(self, load_json, load_charset) -> dict[str, Any]:
        if self._metadata is not None:
            return self._metadata
        if self.metadata_path.suffix.lower() == ".json":
            metadata = load_json(self.metadata_path)
        else:
            metadata = {
                "charset": load_charset(self.metadata_path),
                "blank_index": 0,
                "image_width": 144,
                "image_height": 32,
            }
        self._metadata = metadata
        return metadata

    def _runtime(self):
        if self._rknn is not None:
            return self._rknn
        try:
            from rknnlite.api import RKNNLite
        except ImportError as exc:
            raise RuntimeError("未安装 rknn-toolkit-lite2，无法使用 RKNN OCR 后端。") from exc

        rknn = RKNNLite()
        ret = rknn.load_rknn(str(self.model_path))
        if ret != 0:
            raise RuntimeError(f"加载 RKNN OCR 模型失败：{self.model_path}")
        ret = rknn.init_runtime()
        if ret != 0:
            rknn.release()
            raise RuntimeError("初始化 RKNN OCR runtime 失败")
        self._rknn = rknn
        return rknn


def read_plate_from_file(path: str | Path, reader: PlateReader) -> PlateResult:
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"无法读取图片：{path}")
    return reader.read_plate(image)


def read_template_plate_from_file(
    path: str | Path,
    charset: str = "123456789ABCDEFGHJKLMNPRTUVWY",
    plate_length: int = 6,
) -> PlateResult:
    return read_plate_from_file(path, TemplatePlateReader(charset=charset, plate_length=plate_length))


def read_torch_ctc_plate_from_file(path: str | Path, model_path: str | Path, device: str = "cpu") -> PlateResult:
    return read_plate_from_file(path, TorchCtcPlateReader(model_path=model_path, device=device))


def read_onnx_ctc_plate_from_file(
    path: str | Path,
    model_path: str | Path,
    metadata_path: str | Path | None = None,
) -> PlateResult:
    return read_plate_from_file(path, OnnxCtcPlateReader(model_path=model_path, metadata_path=metadata_path))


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


def _to_gray(cv2, image: Any):
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _binary_plate(cv2, gray):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:
        # 背景过亮时取反，让字符成为白色前景。
        inverted = cv2.bitwise_not(binary)
        if inverted.mean() < binary.mean():
            binary = inverted
    return binary


def _split_fixed_segments(cv2, binary, plate_length: int, char_width: int, char_height: int):
    height, width = binary.shape[:2]
    segments = []
    for index in range(plate_length):
        x1 = int(index * width / plate_length)
        x2 = int((index + 1) * width / plate_length)
        segment = binary[:, x1:x2]
        segment = cv2.resize(segment, (char_width, char_height), interpolation=cv2.INTER_LINEAR)
        _, segment = cv2.threshold(segment, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        segments.append(segment)
    return segments


def _match_template(segment, templates: dict[str, Any]) -> tuple[str, float]:
    best_char = ""
    best_score = -1.0
    for char, template in templates.items():
        score = _binary_similarity(segment, template)
        if score > best_score:
            best_char = char
            best_score = score
    return best_char, max(0.0, min(1.0, best_score))


def _binary_similarity(left, right) -> float:
    import numpy as np

    left_bool = left > 0
    right_bool = right > 0
    union = np.logical_or(left_bool, right_bool).sum()
    if union == 0:
        return 0.0
    intersection = np.logical_and(left_bool, right_bool).sum()
    return float(intersection / union)
