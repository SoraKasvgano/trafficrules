from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .vision import UltralyticsYoloAnalyzer


@dataclass(frozen=True, slots=True)
class DemoDatasetResult:
    dataset_dir: Path
    yaml_path: Path
    label_path: Path


def create_vehicle_demo_dataset(
    image_path: str | Path,
    output_dir: str | Path = "datasets/vehicle_demo",
    model_path: str = "yolo11n.pt",
    confidence: float = 0.25,
) -> DemoDatasetResult:
    """用预训练 YOLO 对样例图伪标注，生成一个极小训练数据集。

    这个数据集只用于验证训练脚本是否能跑通，不代表真实精度。
    """

    import cv2

    source = Path(image_path)
    output = Path(output_dir)
    train_image_dir = output / "images" / "train"
    val_image_dir = output / "images" / "val"
    train_label_dir = output / "labels" / "train"
    val_label_dir = output / "labels" / "val"
    for directory in [train_image_dir, val_image_dir, train_label_dir, val_label_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(source))
    if image is None:
        raise RuntimeError(f"无法读取图片：{source}")
    height, width = image.shape[:2]

    analyzer = UltralyticsYoloAnalyzer(model_path=model_path, confidence=confidence, device="cpu")
    analysis = analyzer.analyze(image, frame_index=0, timestamp_ms=0)
    vehicle = next((item for item in analysis.detections if item.label.lower() in {"car", "bus", "truck"}), None)
    if vehicle is None:
        raise RuntimeError("样例图中未检测到 car/bus/truck，无法生成 demo 数据集。")

    target_name = source.name
    shutil.copy2(source, train_image_dir / target_name)
    shutil.copy2(source, val_image_dir / target_name)
    label_text = _bbox_to_yolo_label(vehicle.bbox_xyxy, width=width, height=height)
    label_name = source.with_suffix(".txt").name
    (train_label_dir / label_name).write_text(label_text, encoding="utf-8")
    (val_label_dir / label_name).write_text(label_text, encoding="utf-8")

    yaml_path = output / "vehicle_demo.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names: ['vehicle']",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return DemoDatasetResult(dataset_dir=output, yaml_path=yaml_path, label_path=train_label_dir / label_name)


def _bbox_to_yolo_label(
    bbox_xyxy: tuple[float, float, float, float],
    width: int,
    height: int,
) -> str:
    x1, y1, x2, y2 = bbox_xyxy
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"

