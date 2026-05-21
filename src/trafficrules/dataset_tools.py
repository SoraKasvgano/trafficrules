from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .vision import UltralyticsYoloAnalyzer


@dataclass(frozen=True, slots=True)
class DemoDatasetResult:
    dataset_dir: Path
    yaml_path: Path
    label_path: Path


@dataclass(frozen=True, slots=True)
class YoloDatasetResult:
    dataset_dir: Path
    yaml_path: Path
    train_images: int
    val_images: int


CCPD_PROVINCES = [
    "皖",
    "沪",
    "津",
    "渝",
    "冀",
    "晋",
    "蒙",
    "辽",
    "吉",
    "黑",
    "苏",
    "浙",
    "京",
    "闽",
    "赣",
    "鲁",
    "豫",
    "鄂",
    "湘",
    "粤",
    "桂",
    "琼",
    "川",
    "贵",
    "云",
    "藏",
    "陕",
    "甘",
    "青",
    "宁",
    "新",
]
CCPD_ADS = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "J",
    "K",
    "L",
    "M",
    "N",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
]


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


def create_synthetic_plate_dataset(
    output_dir: str | Path = "datasets/plate_synthetic",
    train_count: int = 80,
    val_count: int = 20,
    width: int = 640,
    height: int = 360,
    seed: int = 2026,
) -> YoloDatasetResult:
    """生成一个车牌检测合成数据集，只用于训练链路烟测。"""

    import cv2
    import numpy as np

    output = Path(output_dir)
    _prepare_yolo_dirs(output)
    rng = random.Random(seed)

    split_counts = {"train": train_count, "val": val_count}
    for split, count in split_counts.items():
        for index in range(count):
            image, bbox, plate_text = _make_synthetic_plate_image(cv2, np, rng, width, height)
            stem = f"{split}_{index:05d}"
            image_path = output / "images" / split / f"{stem}.jpg"
            label_path = output / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(image_path), image)
            label_path.write_text(_bbox_to_yolo_label(bbox, width=width, height=height), encoding="utf-8")
            with (output / f"ocr_{split}.txt").open("a", encoding="utf-8") as file:
                file.write(f"images/{split}/{stem}.jpg {plate_text}\n")

    yaml_path = _write_yolo_yaml(output, "plate_synthetic.yaml", ["license_plate"])
    return YoloDatasetResult(output, yaml_path, train_count, val_count)


def create_synthetic_road_dataset(
    output_dir: str | Path = "datasets/road_synthetic",
    train_count: int = 80,
    val_count: int = 20,
    width: int = 640,
    height: int = 360,
    seed: int = 2027,
) -> YoloDatasetResult:
    """生成道路语义合成数据集，用于违规规则所需视觉事实的训练烟测。"""

    import cv2
    import numpy as np

    output = Path(output_dir)
    _prepare_yolo_dirs(output)
    rng = random.Random(seed)
    names = ["solid_line", "stop_line", "traffic_light_red", "traffic_light_green", "bus_lane_mark"]

    split_counts = {"train": train_count, "val": val_count}
    for split, count in split_counts.items():
        for index in range(count):
            image, labels = _make_synthetic_road_image(cv2, np, rng, width, height)
            stem = f"{split}_{index:05d}"
            image_path = output / "images" / split / f"{stem}.jpg"
            label_path = output / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(image_path), image)
            label_path.write_text("".join(labels), encoding="utf-8")

    yaml_path = _write_yolo_yaml(output, "road_synthetic.yaml", names)
    return YoloDatasetResult(output, yaml_path, train_count, val_count)


def import_ccpd_plate_dataset(
    source_dir: str | Path,
    output_dir: str | Path = "datasets/plate_ccpd",
    max_images: int | None = None,
    val_ratio: float = 0.2,
) -> YoloDatasetResult:
    """把 CCPD 文件名标注转换为 YOLO 车牌检测数据集。

    CCPD 文件名包含车牌框和字符编码。这里提取车牌框用于检测训练，
    同时生成 OCR 清单，便于后续训练轻量车牌识别模型。
    """

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio 必须在 0 到 1 之间")

    source = Path(source_dir)
    output = Path(output_dir)
    _prepare_yolo_dirs(output)

    images = [path for path in _iter_images(source) if parse_ccpd_filename(path.name) is not None]
    images.sort()
    if max_images is not None:
        images = images[:max_images]
    if not images:
        raise RuntimeError(f"没有在 CCPD 目录中找到可解析图片：{source}")

    val_every = max(2, round(1 / val_ratio))
    train_count = 0
    val_count = 0
    for index, image_path in enumerate(images):
        annotation = parse_ccpd_filename(image_path.name)
        if annotation is None:
            continue

        split = "val" if index % val_every == 0 else "train"
        target_stem = f"{image_path.stem}_{index:06d}"
        target_image = output / "images" / split / f"{target_stem}{image_path.suffix.lower()}"
        target_label = output / "labels" / split / f"{target_stem}.txt"
        shutil.copy2(image_path, target_image)

        width, height = _read_image_size(image_path)
        target_label.write_text(_bbox_to_yolo_label(annotation["bbox"], width=width, height=height), encoding="utf-8")
        with (output / f"ocr_{split}.txt").open("a", encoding="utf-8") as file:
            file.write(f"images/{split}/{target_image.name} {annotation['plate']}\n")

        if split == "train":
            train_count += 1
        else:
            val_count += 1

    yaml_path = _write_yolo_yaml(output, "plate_ccpd.yaml", ["license_plate"])
    return YoloDatasetResult(output, yaml_path, train_count, val_count)


def parse_ccpd_filename(filename: str) -> dict | None:
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) < 5:
        return None
    try:
        bbox = _parse_ccpd_bbox(parts[2])
        plate = _parse_ccpd_plate(parts[4])
    except (IndexError, ValueError):
        return None
    return {"bbox": bbox, "plate": plate}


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


def _prepare_yolo_dirs(output: Path) -> None:
    for split in ["train", "val"]:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)
        ocr_path = output / f"ocr_{split}.txt"
        if ocr_path.exists():
            ocr_path.unlink()


def _write_yolo_yaml(output: Path, filename: str, names: list[str]) -> Path:
    yaml_path = output / filename
    if len(names) == 1:
        names_text = f"names: ['{names[0]}']"
    else:
        lines = ["names:"]
        lines.extend(f"  {index}: {name}" for index, name in enumerate(names))
        names_text = "\n".join(lines)
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                f"nc: {len(names)}",
                names_text,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def _make_synthetic_plate_image(cv2, np, rng: random.Random, width: int, height: int):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    base = rng.randint(70, 145)
    image[:, :] = (base, base + rng.randint(-12, 18), base + rng.randint(-12, 18))

    horizon = rng.randint(height // 5, height // 2)
    cv2.rectangle(image, (0, horizon), (width, height), (45, 48, 48), -1)
    for lane_x in [width // 3, width * 2 // 3]:
        cv2.line(image, (lane_x, horizon), (lane_x + rng.randint(-60, 60), height), (210, 210, 210), 2)

    car_w = rng.randint(width // 4, width // 2)
    car_h = rng.randint(height // 4, height // 2)
    car_x1 = rng.randint(20, max(21, width - car_w - 20))
    car_y1 = rng.randint(max(20, horizon - 20), max(21, height - car_h - 20))
    car_x2 = car_x1 + car_w
    car_y2 = car_y1 + car_h
    car_color = (rng.randint(40, 220), rng.randint(40, 220), rng.randint(40, 220))
    cv2.rectangle(image, (car_x1, car_y1), (car_x2, car_y2), car_color, -1)
    cv2.rectangle(image, (car_x1, car_y1), (car_x2, car_y2), (20, 20, 20), 2)
    cv2.rectangle(image, (car_x1 + 20, car_y1 + 20), (car_x2 - 20, car_y1 + car_h // 2), (35, 45, 55), -1)

    plate_w = max(54, car_w // rng.randint(4, 6))
    plate_h = max(18, plate_w // 4)
    plate_x1 = rng.randint(car_x1 + 15, max(car_x1 + 16, car_x2 - plate_w - 15))
    plate_y1 = rng.randint(car_y1 + car_h // 2, max(car_y1 + car_h // 2 + 1, car_y2 - plate_h - 12))
    plate_x2 = plate_x1 + plate_w
    plate_y2 = plate_y1 + plate_h
    plate_color = (220, 120, 20) if rng.random() < 0.7 else (35, 180, 35)
    cv2.rectangle(image, (plate_x1, plate_y1), (plate_x2, plate_y2), plate_color, -1)
    cv2.rectangle(image, (plate_x1, plate_y1), (plate_x2, plate_y2), (245, 245, 245), 1)

    plate_text = _random_plate_text(rng)
    font_scale = max(0.35, plate_h / 42)
    cv2.putText(
        image,
        plate_text[-6:],
        (plate_x1 + 3, plate_y2 - max(4, plate_h // 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    noise = rng.randint(0, 8)
    if noise:
        image = cv2.add(image, np.random.default_rng(rng.randint(0, 1_000_000)).integers(0, noise, image.shape, dtype=np.uint8))

    return image, (plate_x1, plate_y1, plate_x2, plate_y2), plate_text


def _make_synthetic_road_image(cv2, np, rng: random.Random, width: int, height: int):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (80, 82, 78)
    labels: list[str] = []

    sky_h = rng.randint(height // 5, height // 3)
    cv2.rectangle(image, (0, 0), (width, sky_h), (rng.randint(120, 180), rng.randint(150, 200), 200), -1)

    solid_x = rng.randint(width // 4, width // 2)
    cv2.line(image, (solid_x, sky_h), (solid_x - rng.randint(20, 80), height), (245, 245, 245), 5)
    labels.append(_bbox_to_yolo_class_label(0, (solid_x - 8, sky_h, solid_x + 8, height), width, height))

    stop_y = rng.randint(height * 2 // 3, height - 40)
    cv2.rectangle(image, (width // 5, stop_y), (width * 4 // 5, stop_y + 12), (245, 245, 245), -1)
    labels.append(_bbox_to_yolo_class_label(1, (width // 5, stop_y, width * 4 // 5, stop_y + 12), width, height))

    light_x = rng.randint(width * 2 // 3, width - 70)
    light_y = rng.randint(20, max(21, sky_h - 65))
    cv2.rectangle(image, (light_x, light_y), (light_x + 34, light_y + 74), (20, 20, 20), -1)
    is_red = rng.random() < 0.5
    red_color = (0, 0, 255) if is_red else (45, 45, 80)
    green_color = (0, 255, 0) if not is_red else (40, 80, 40)
    cv2.circle(image, (light_x + 17, light_y + 20), 10, red_color, -1)
    cv2.circle(image, (light_x + 17, light_y + 54), 10, green_color, -1)
    labels.append(
        _bbox_to_yolo_class_label(2 if is_red else 3, (light_x, light_y, light_x + 34, light_y + 74), width, height)
    )

    if rng.random() < 0.4:
        x1 = rng.randint(20, width // 3)
        y1 = rng.randint(stop_y + 15, height - 25)
        cv2.rectangle(image, (x1, y1), (x1 + 130, y1 + 22), (40, 120, 200), -1)
        cv2.putText(image, "BUS", (x1 + 20, y1 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        labels.append(_bbox_to_yolo_class_label(4, (x1, y1, x1 + 130, y1 + 22), width, height))

    image = cv2.GaussianBlur(image, (3, 3), 0)
    return image, labels


def _bbox_to_yolo_class_label(
    class_id: int,
    bbox_xyxy: tuple[float, float, float, float],
    width: int,
    height: int,
) -> str:
    x1, y1, x2, y2 = bbox_xyxy
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def _random_plate_text(rng: random.Random) -> str:
    province = rng.choice(CCPD_PROVINCES)
    prefix = rng.choice(CCPD_ADS[:24])
    tail = "".join(rng.choice(CCPD_ADS) for _ in range(5))
    return f"{province}{prefix}{tail}"


def _iter_images(root: Path) -> Iterable[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    return (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def _read_image_size(image_path: Path) -> tuple[int, int]:
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"无法读取图片：{image_path}")
    height, width = image.shape[:2]
    return width, height


def _parse_ccpd_bbox(value: str) -> tuple[float, float, float, float]:
    left_top, right_bottom = value.split("_")
    x1, y1 = [float(item) for item in left_top.split("&")]
    x2, y2 = [float(item) for item in right_bottom.split("&")]
    return x1, y1, x2, y2


def _parse_ccpd_plate(value: str) -> str:
    indexes = [int(item) for item in value.split("_")]
    if len(indexes) < 2:
        raise ValueError("CCPD 车牌编码长度不足")
    province = _safe_index(CCPD_PROVINCES, indexes[0])
    rest = "".join(_safe_index(CCPD_ADS, index) for index in indexes[1:])
    return province + rest


def _safe_index(values: list[str], index: int) -> str:
    if 0 <= index < len(values):
        return values[index]
    return "?"
