from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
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


class PlateReaderLike(Protocol):
    def read_plate(self, image: Any) -> Any:
        """读取车牌文字，返回带 text/confidence 字段的结果。"""


class NullAnalyzer:
    version = "null-analyzer"

    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            model_versions={"analyzer": self.version},
        )


class CompositeFrameAnalyzer:
    """组合多个分析器，把车辆、道路语义、交通标志等检测合并到同一帧。"""

    def __init__(self, analyzers: list[FrameAnalyzer]) -> None:
        if not analyzers:
            raise ValueError("至少需要一个分析器")
        self.analyzers = analyzers

    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        combined = FrameAnalysis(frame_index=frame_index, timestamp_ms=timestamp_ms)
        for analyzer in self.analyzers:
            analysis = analyzer.analyze(frame, frame_index=frame_index, timestamp_ms=timestamp_ms)
            combined.detections.extend(analysis.detections)
            combined.observations.update(analysis.observations)
            combined.model_versions.update(analysis.model_versions)
            combined.timings_ms.update(analysis.timings_ms)
        return combined


DEFAULT_LABEL_MAP: dict[str, str] = {
    "plate": "license_plate",
    "number_plate": "license_plate",
    "licence_plate": "license_plate",
    "licenseplate": "license_plate",
    "车牌": "license_plate",
    "red_light": "traffic_light_red",
    "traffic_red": "traffic_light_red",
    "red": "traffic_light_red",
    "green_light": "traffic_light_green",
    "yellow_light": "traffic_light_yellow",
    "lane": "lane_line",
    "lane_line": "lane_line",
    "solid": "solid_line",
    "solid_line": "solid_line",
    "stopline": "stop_line",
    "stop_line": "stop_line",
}


class LabelMappingAnalyzer:
    """把不同数据集/模型的标签名映射为规则层统一标签。"""

    def __init__(self, base: FrameAnalyzer, label_map: dict[str, str] | None = None) -> None:
        self.base = base
        self.label_map = {key.lower(): value for key, value in (label_map or {}).items()}

    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        analysis = self.base.analyze(frame, frame_index=frame_index, timestamp_ms=timestamp_ms)
        for detection in analysis.detections:
            original_label = detection.label
            mapped_label = normalize_detection_label(original_label, self.label_map)
            if mapped_label == original_label:
                continue
            detection.attributes.setdefault("original_label", original_label)
            detection.attributes.setdefault("normalized_label", mapped_label)
            detection.label = mapped_label
        return analysis


class PlateAssociationAnalyzer:
    """把车牌 OCR 结果绑定到同一帧中的车辆检测框。"""

    def __init__(
        self,
        base: FrameAnalyzer,
        plate_reader: PlateReaderLike | None,
        vehicle_labels: set[str] | None = None,
        plate_labels: set[str] | None = None,
        ocr_interval_frames: int = 5,
        min_confidence: float = 0.01,
    ) -> None:
        self.base = base
        self.plate_reader = plate_reader
        self.vehicle_labels = {label.lower() for label in (vehicle_labels or _default_vehicle_labels())}
        self.plate_labels = {label.lower() for label in (plate_labels or {"license_plate", "plate", "number_plate", "车牌"})}
        self.ocr_interval_frames = max(1, int(ocr_interval_frames))
        self.min_confidence = min_confidence

    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        analysis = self.base.analyze(frame, frame_index=frame_index, timestamp_ms=timestamp_ms)
        if self.plate_reader is None or frame_index % self.ocr_interval_frames != 0:
            return analysis

        started = perf_counter()
        vehicle_detections = [
            detection for detection in analysis.detections if detection.label.lower() in self.vehicle_labels
        ]
        plate_detections = [
            detection for detection in analysis.detections if detection.label.lower() in self.plate_labels
        ]
        for vehicle in vehicle_detections:
            plate_bbox = _best_plate_bbox(vehicle.bbox_xyxy, plate_detections)
            crop_bbox = plate_bbox or _fallback_plate_roi(vehicle.bbox_xyxy)
            crop = _crop_bbox(frame, crop_bbox)
            if crop is None:
                continue

            result = self.plate_reader.read_plate(crop)
            text = str(getattr(result, "text", "") or "")
            confidence = float(getattr(result, "confidence", 0.0) or 0.0)
            if not text or text == "UNKNOWN" or confidence < self.min_confidence:
                continue

            vehicle.attributes["plate"] = text
            vehicle.attributes["plate_confidence"] = confidence
            vehicle.attributes["plate_source"] = "plate_association"
            vehicle.attributes["plate_bbox_xyxy"] = plate_bbox or crop_bbox

        elapsed_ms = (perf_counter() - started) * 1000
        analysis.timings_ms["plate_ocr"] = elapsed_ms
        if self.plate_reader is not None:
            analysis.model_versions.setdefault("plate_ocr", self.plate_reader.__class__.__name__)
        return analysis


class UltralyticsYoloAnalyzer:
    """Ultralytics YOLO 适配器。

    该类只负责把模型输出转换为项目内部的 Detection 结构，不直接做违法定性。
    """

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.35,
        device: str | None = None,
        role: str = "vehicle_detector",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("未安装 ultralytics，请先安装 vision 依赖或改用 RKNN/ONNX 适配器。") from exc

        self.model_path = model_path
        self.confidence = confidence
        self.device = device
        self.role = role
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
            model_versions={self.role: self.model_path},
            timings_ms={self.role: elapsed_ms},
        )


@dataclass(frozen=True, slots=True)
class _DecodedDetection:
    class_id: int
    class_count: int
    confidence: float
    bbox_xyxy: BBox


class RknnYoloAnalyzer:
    """RKNNLite YOLO 检测适配器。

    支持两类常见检测输出：
    - Ultralytics/YOLOv5/YOLOv8 的单输出扁平张量，例如 [1,84,8400] 或 [1,25200,85]。
    - Rockchip model zoo YOLOv8 优化模型的多输出 DFL 张量，例如 box/class/score_sum 三元组。
    """

    def __init__(
        self,
        model_path: str | Path,
        confidence: float = 0.35,
        role: str = "vehicle_detector",
        input_size: int | tuple[int, int] = 640,
        class_names: list[str] | dict[int | str, str] | None = None,
        nms_iou: float = 0.45,
        layout: str = "nhwc",
        normalize: str = "none",
        box_format: str = "xywh",
        output_format: str = "auto",
        runtime: Any | None = None,
    ) -> None:
        self.model_path = _resolve_rknn_model_path(model_path)
        self.confidence = confidence
        self.role = role
        self.input_width, self.input_height = _normalize_input_size(input_size)
        self.class_names = _normalize_class_names(class_names)
        self.nms_iou = nms_iou
        self.layout = layout
        self.normalize = normalize
        self.box_format = box_format
        self.output_format = output_format
        self._rknn = runtime
        self._owns_runtime = runtime is None

    def analyze(self, frame: Any, frame_index: int, timestamp_ms: int) -> FrameAnalysis:
        started = perf_counter()
        tensor, meta = _preprocess_yolo_frame(
            frame,
            input_width=self.input_width,
            input_height=self.input_height,
            layout=self.layout,
            normalize=self.normalize,
        )
        outputs = self._runtime().inference(inputs=[tensor])
        if outputs is None:
            outputs = []
        decoded = self._decode(outputs, meta)
        kept = _nms(decoded, iou_threshold=self.nms_iou)
        detections = [
            Detection(
                label=self._label_for_class(item.class_id, item.class_count),
                confidence=item.confidence,
                bbox_xyxy=item.bbox_xyxy,
                attributes={"backend": "rknn", "class_id": item.class_id},
            )
            for item in kept
        ]
        elapsed_ms = (perf_counter() - started) * 1000
        return FrameAnalysis(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=detections,
            model_versions={self.role: str(self.model_path)},
            timings_ms={self.role: elapsed_ms},
        )

    def close(self) -> None:
        if self._rknn is not None and self._owns_runtime:
            self._rknn.release()
            self._rknn = None

    def _runtime(self):
        if self._rknn is not None:
            return self._rknn
        try:
            from rknnlite.api import RKNNLite
        except ImportError as exc:
            raise RuntimeError("未安装 rknn-toolkit-lite2，无法使用 RKNN YOLO 检测后端。") from exc

        rknn = RKNNLite()
        ret = rknn.load_rknn(str(self.model_path))
        if ret != 0:
            raise RuntimeError(f"加载 RKNN YOLO 模型失败：{self.model_path}")
        ret = rknn.init_runtime()
        if ret != 0:
            rknn.release()
            raise RuntimeError("初始化 RKNN YOLO runtime 失败")
        self._rknn = rknn
        return rknn

    def _decode(self, outputs: list[Any], meta: dict[str, float]) -> list[_DecodedDetection]:
        if not outputs:
            return []
        if self.output_format in {"auto", "flat"} and len(outputs) == 1:
            return _decode_flat_yolo_output(
                outputs[0],
                confidence=self.confidence,
                input_width=self.input_width,
                input_height=self.input_height,
                meta=meta,
                box_format=self.box_format,
                explicit_class_count=len(self.class_names) if self.class_names else None,
            )
        if self.output_format in {"auto", "rknn_yolov8"}:
            decoded = _decode_rknn_yolov8_outputs(
                outputs,
                confidence=self.confidence,
                input_width=self.input_width,
                input_height=self.input_height,
                meta=meta,
            )
            if decoded or self.output_format == "rknn_yolov8":
                return decoded
        return _decode_flat_yolo_output(
            outputs[0],
            confidence=self.confidence,
            input_width=self.input_width,
            input_height=self.input_height,
            meta=meta,
            box_format=self.box_format,
            explicit_class_count=len(self.class_names) if self.class_names else None,
        )

    def _label_for_class(self, class_id: int, class_count: int) -> str:
        if self.class_names and 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        if self.role == "plate_detector":
            return "license_plate"
        if self.role == "vehicle_detector":
            if class_count == 1:
                return "vehicle"
            if class_count == len(COCO_CLASS_NAMES) and 0 <= class_id < len(COCO_CLASS_NAMES):
                return COCO_CLASS_NAMES[class_id]
        if self.role == "road_semantics" and 0 <= class_id < len(DEFAULT_ROAD_CLASS_NAMES):
            return DEFAULT_ROAD_CLASS_NAMES[class_id]
        return str(class_id)


COCO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


DEFAULT_ROAD_CLASS_NAMES = [
    "lane_line",
    "solid_line",
    "stop_line",
    "traffic_light_red",
    "traffic_light_green",
    "traffic_light_yellow",
    "bus_lane_mark",
    "arrow_mark",
]


def normalize_detection_label(label: str, label_map: dict[str, str] | None = None) -> str:
    raw = str(label).strip()
    lower = raw.lower()
    if label_map and lower in label_map:
        return label_map[lower]
    if lower in DEFAULT_LABEL_MAP:
        return DEFAULT_LABEL_MAP[lower]
    if lower.startswith("pl") and lower[2:].isdigit():
        return "traffic_sign_speed_limit"
    if lower.startswith("p") and len(lower) > 1:
        return "traffic_sign_prohibition"
    if lower.startswith("w") and len(lower) > 1:
        return "traffic_sign_warning"
    if lower.startswith("i") and len(lower) > 1:
        return "traffic_sign_instruction"
    return raw


def _resolve_rknn_model_path(model_path: str | Path) -> Path:
    path = Path(model_path)
    if path.is_dir():
        candidates = sorted(path.glob("*.rknn"))
        if not candidates:
            raise FileNotFoundError(f"RKNN 模型目录中没有 .rknn 文件：{path}")
        return candidates[0]
    return path


def _normalize_input_size(input_size: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(input_size, int):
        return input_size, input_size
    if len(input_size) != 2:
        raise ValueError("input_size 必须是整数或 [width, height]")
    return int(input_size[0]), int(input_size[1])


def _normalize_class_names(class_names: list[str] | dict[int | str, str] | None) -> list[str]:
    if class_names is None:
        return []
    if isinstance(class_names, dict):
        normalized: dict[int, str] = {int(key): str(value) for key, value in class_names.items()}
        return [normalized.get(index, str(index)) for index in range(max(normalized.keys(), default=-1) + 1)]
    return [str(item) for item in class_names]


def _preprocess_yolo_frame(
    frame: Any,
    input_width: int,
    input_height: int,
    layout: str,
    normalize: str,
):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("RKNN YOLO 预处理需要 opencv-python 和 numpy。") from exc

    height, width = frame.shape[:2]
    scale = min(input_width / width, input_height / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    pad_x = (input_width - resized_width) / 2
    pad_y = (input_height - resized_height) / 2

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_height, input_width, 3), 114, dtype=np.uint8)
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))
    canvas[top : top + resized_height, left : left + resized_width] = resized

    tensor = canvas.astype(np.float32 if normalize != "none" else np.uint8)
    if normalize == "0_1":
        tensor = tensor / 255.0
    elif normalize == "minus_0.5_div_0.5":
        tensor = (tensor / 255.0 - 0.5) / 0.5
    elif normalize != "none":
        raise ValueError(f"未知 RKNN YOLO 归一化方式：{normalize}")

    if layout == "nchw":
        tensor = np.transpose(tensor, (2, 0, 1))
    elif layout != "nhwc":
        raise ValueError(f"未知 RKNN YOLO 输入布局：{layout}")
    tensor = np.expand_dims(tensor, axis=0)
    return tensor, {
        "scale": scale,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "image_width": float(width),
        "image_height": float(height),
    }


def _decode_flat_yolo_output(
    output: Any,
    confidence: float,
    input_width: int,
    input_height: int,
    meta: dict[str, float],
    box_format: str = "xywh",
    explicit_class_count: int | None = None,
) -> list[_DecodedDetection]:
    _, np = _require_numpy()
    array = np.asarray(output)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        return []
    if array.shape[0] >= 5 and array.shape[0] <= 512 and (
        array.shape[1] > array.shape[0] or array.shape[1] < 5
    ):
        array = array.T
    if array.shape[1] < 5:
        return []

    detections: list[_DecodedDetection] = []
    for row in array:
        parsed = _parse_flat_yolo_row(row, explicit_class_count=explicit_class_count)
        if parsed is None:
            continue
        cx, cy, width, height, score, class_id, class_count = parsed
        if score < confidence:
            continue
        if max(abs(cx), abs(cy), abs(width), abs(height)) <= 2.0:
            cx *= input_width
            width *= input_width
            cy *= input_height
            height *= input_height
        if box_format == "xyxy":
            bbox = (cx, cy, width, height)
        else:
            bbox = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
        detections.append(
            _DecodedDetection(
                class_id=class_id,
                class_count=class_count,
                confidence=float(score),
                bbox_xyxy=_scale_bbox_to_original(bbox, meta),
            )
        )
    return detections


def _parse_flat_yolo_row(row: Any, explicit_class_count: int | None) -> tuple[float, float, float, float, float, int, int] | None:
    _, np = _require_numpy()
    values = np.asarray(row, dtype=np.float32)
    cx, cy, width, height = [float(item) for item in values[:4]]
    rest = values[4:]
    if explicit_class_count is not None and explicit_class_count > 0 and len(rest) >= explicit_class_count:
        class_scores = rest[-explicit_class_count:]
        class_id = int(class_scores.argmax())
        score = float(class_scores[class_id])
        if len(rest) > explicit_class_count:
            score *= float(rest[0])
        return cx, cy, width, height, score, class_id, explicit_class_count
    if len(rest) == 1:
        return cx, cy, width, height, float(rest[0]), 0, 1
    if len(rest) == 2 and float(rest[1]).is_integer() and rest[1] > 1:
        return cx, cy, width, height, float(rest[0]), int(rest[1]), int(rest[1]) + 1
    if len(rest) < 2:
        return None
    class_scores = rest
    objectness = None
    if len(rest) > 3 and 0.0 <= float(rest[0]) <= 1.0 and float(rest[1:].max()) <= 1.0:
        objectness = float(rest[0])
        class_scores = rest[1:]
    class_id = int(class_scores.argmax())
    score = float(class_scores[class_id])
    if objectness is not None:
        score *= objectness
    return cx, cy, width, height, score, class_id, len(class_scores)


def _decode_rknn_yolov8_outputs(
    outputs: list[Any],
    confidence: float,
    input_width: int,
    input_height: int,
    meta: dict[str, float],
) -> list[_DecodedDetection]:
    _, np = _require_numpy()
    arrays = [np.asarray(output) for output in outputs]
    groups = _group_rknn_yolov8_outputs(arrays)
    detections: list[_DecodedDetection] = []
    for box_logits, class_scores, score_sum in groups:
        class_scores = _squeeze_batch(class_scores)
        box_logits = _squeeze_batch(box_logits)
        if score_sum is not None:
            score_sum = _squeeze_batch(score_sum)
        if class_scores.ndim != 3 or box_logits.ndim != 3:
            continue
        class_count, grid_h, grid_w = class_scores.shape
        stride_x = input_width / grid_w
        stride_y = input_height / grid_h
        boxes = _decode_dfl_boxes(box_logits)
        for y in range(grid_h):
            for x in range(grid_w):
                if score_sum is not None and score_sum.ndim == 3 and float(score_sum[0, y, x]) < confidence:
                    continue
                scores = class_scores[:, y, x]
                class_id = int(scores.argmax())
                score = float(scores[class_id])
                if score < confidence:
                    continue
                left, top, right, bottom = [float(item) for item in boxes[:, y, x]]
                cx = (x + 0.5) * stride_x
                cy = (y + 0.5) * stride_y
                bbox = (
                    cx - left * stride_x,
                    cy - top * stride_y,
                    cx + right * stride_x,
                    cy + bottom * stride_y,
                )
                detections.append(
                    _DecodedDetection(
                        class_id=class_id,
                        class_count=class_count,
                        confidence=score,
                        bbox_xyxy=_scale_bbox_to_original(bbox, meta),
                    )
                )
    return detections


def _group_rknn_yolov8_outputs(arrays: list[Any]) -> list[tuple[Any, Any, Any | None]]:
    squeezed = [_squeeze_batch(array) for array in arrays]
    box_outputs = [array for array in squeezed if array.ndim == 3 and array.shape[0] % 4 == 0 and array.shape[0] >= 16]
    class_outputs = [array for array in squeezed if array.ndim == 3 and not (array.shape[0] % 4 == 0 and array.shape[0] >= 16)]
    groups = []
    for box in box_outputs:
        candidates = [array for array in class_outputs if array.shape[1:] == box.shape[1:] and array.shape[0] != 1]
        if not candidates:
            continue
        classes = max(candidates, key=lambda array: array.shape[0])
        score_sum = next((array for array in class_outputs if array.shape[1:] == box.shape[1:] and array.shape[0] == 1), None)
        groups.append((box, classes, score_sum))
    return groups


def _squeeze_batch(array: Any):
    _, np = _require_numpy()
    value = np.asarray(array)
    while value.ndim > 3 and value.shape[0] == 1:
        value = value[0]
    return value


def _decode_dfl_boxes(box_logits: Any):
    _, np = _require_numpy()
    box_logits = np.asarray(box_logits, dtype=np.float32)
    channels, grid_h, grid_w = box_logits.shape
    reg_max = channels // 4
    values = box_logits.reshape(4, reg_max, grid_h, grid_w)
    probs = _softmax_np(values, axis=1)
    bins = np.arange(reg_max, dtype=np.float32).reshape(1, reg_max, 1, 1)
    return (probs * bins).sum(axis=1)


def _scale_bbox_to_original(bbox: BBox, meta: dict[str, float]) -> BBox:
    x1, y1, x2, y2 = bbox
    scale = meta["scale"]
    pad_x = meta["pad_x"]
    pad_y = meta["pad_y"]
    width = meta["image_width"]
    height = meta["image_height"]
    return (
        max(0.0, min(width, (x1 - pad_x) / scale)),
        max(0.0, min(height, (y1 - pad_y) / scale)),
        max(0.0, min(width, (x2 - pad_x) / scale)),
        max(0.0, min(height, (y2 - pad_y) / scale)),
    )


def _nms(detections: list[_DecodedDetection], iou_threshold: float) -> list[_DecodedDetection]:
    kept: list[_DecodedDetection] = []
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if all(_bbox_iou(detection.bbox_xyxy, kept_item.bbox_xyxy) <= iou_threshold for kept_item in kept):
            kept.append(detection)
    return kept


def _bbox_iou(left: BBox, right: BBox) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    inter_x1 = max(lx1, rx1)
    inter_y1 = max(ly1, ry1)
    inter_x2 = min(lx2, rx2)
    inter_y2 = min(ly2, ry2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _softmax_np(values: Any, axis: int = -1):
    _, np = _require_numpy()
    shifted = values - values.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("RKNN YOLO 后处理需要 numpy。") from exc
    return None, np


def _default_vehicle_labels() -> set[str]:
    return {"car", "truck", "bus", "van", "motorcycle", "vehicle", "车辆", "小汽车", "货车", "客车"}


def _best_plate_bbox(
    vehicle_bbox: BBox,
    plate_detections: list[Detection],
) -> BBox | None:
    candidates = [
        detection
        for detection in plate_detections
        if _bbox_contains_point(vehicle_bbox, _bbox_center(detection.bbox_xyxy))
    ]
    if not candidates:
        return None
    best = max(candidates, key=lambda detection: detection.confidence)
    return best.bbox_xyxy


def _bbox_center(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _bbox_contains_point(bbox: BBox, point: tuple[float, float]) -> bool:
    x1, y1, x2, y2 = bbox
    x, y = point
    return x1 <= x <= x2 and y1 <= y <= y2


def _fallback_plate_roi(vehicle_bbox: BBox) -> BBox:
    x1, y1, x2, y2 = vehicle_bbox
    width = x2 - x1
    height = y2 - y1
    return (
        x1 + width * 0.2,
        y1 + height * 0.55,
        x2 - width * 0.2,
        y2 - height * 0.08,
    )


def _crop_bbox(frame: Any, bbox_xyxy: BBox) -> Any | None:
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
