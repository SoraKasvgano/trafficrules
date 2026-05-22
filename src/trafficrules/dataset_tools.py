from __future__ import annotations

import random
import shutil
import json
import tarfile
import zipfile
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


@dataclass(frozen=True, slots=True)
class FrameExtractionResult:
    dataset_dir: Path
    split: str
    frames: int
    image_dir: Path


@dataclass(frozen=True, slots=True)
class OcrDatasetResult:
    dataset_dir: Path
    train_manifest: Path
    val_manifest: Path
    charset_path: Path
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
OCR_SMOKE_CHARSET = "123456789ABCDEFGHJKLMNPRTUVWY"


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


def create_synthetic_ocr_dataset(
    output_dir: str | Path = "datasets/plate_ocr_synthetic",
    train_count: int = 200,
    val_count: int = 50,
    plate_length: int = 6,
    width: int = 144,
    height: int = 32,
    seed: int = 2028,
    charset: str = OCR_SMOKE_CHARSET,
) -> OcrDatasetResult:
    """生成轻量 OCR smoke 数据集。

    该数据集使用 OpenCV 内置字体生成英文/数字车牌裁剪图，只用于验证 OCR
    数据格式和识别接口，不代表中文真实车牌 OCR 精度。
    """

    import cv2
    import numpy as np

    output = Path(output_dir)
    rng = random.Random(seed)
    manifests = {
        "train": output / "train.txt",
        "val": output / "val.txt",
    }
    for split in ["train", "val"]:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        manifests[split].write_text("", encoding="utf-8")

    counts = {"train": train_count, "val": val_count}
    for split, count in counts.items():
        with manifests[split].open("a", encoding="utf-8") as manifest:
            for index in range(count):
                text = "".join(rng.choice(charset) for _ in range(plate_length))
                image = _make_synthetic_ocr_plate_crop(cv2, np, rng, text, width, height)
                filename = f"{split}_{index:05d}.jpg"
                relative_path = f"images/{split}/{filename}"
                cv2.imwrite(str(output / relative_path), image)
                manifest.write(f"{relative_path} {text}\n")

    charset_path = output / "charset.txt"
    charset_path.write_text("".join(sorted(set(charset))) + "\n", encoding="utf-8")
    (output / "meta.json").write_text(
        json.dumps(
            {
                "type": "synthetic_ocr_smoke",
                "plate_length": plate_length,
                "width": width,
                "height": height,
                "charset": "".join(sorted(set(charset))),
                "note": "仅用于 OCR 链路烟测，不代表真实中文车牌精度。",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return OcrDatasetResult(output, manifests["train"], manifests["val"], charset_path, train_count, val_count)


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


def import_ccpd_plate_dataset_from_zip(
    archive_path: str | Path,
    output_dir: str | Path = "datasets/plate_ccpd",
    max_images: int | None = None,
    val_ratio: float = 0.2,
    seed: int = 2029,
    include_keywords: list[str] | None = None,
) -> YoloDatasetResult:
    """从 CCPD zip/tar 压缩包直接抽样生成 YOLO 车牌检测数据集。

    这样可以避免先把 CCPD 全量解压到磁盘。车牌框和车牌文字仍从
    CCPD 文件名中解析，同时生成 `ocr_train.txt` 和 `ocr_val.txt`。
    """

    archive = Path(archive_path)
    if archive.suffix.lower() == ".zip":
        return _import_ccpd_from_zip(
            archive=archive,
            output_dir=output_dir,
            max_images=max_images,
            val_ratio=val_ratio,
            seed=seed,
            include_keywords=include_keywords,
        )
    return _import_ccpd_from_tar(
        archive=archive,
        output_dir=output_dir,
        max_images=max_images,
        val_ratio=val_ratio,
        include_keywords=include_keywords,
    )


def _import_ccpd_from_zip(
    archive: Path,
    output_dir: str | Path,
    max_images: int | None,
    val_ratio: float,
    seed: int,
    include_keywords: list[str] | None,
) -> YoloDatasetResult:
    """从可随机访问的 zip 中抽样导入 CCPD。"""

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio 必须在 0 到 1 之间")

    output = Path(output_dir)
    _prepare_yolo_dirs(output)
    keywords = [item for item in include_keywords or [] if item]

    with zipfile.ZipFile(archive) as zip_file:
        infos = [
            info
            for info in zip_file.infolist()
            if not info.is_dir()
            and Path(info.filename).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            and parse_ccpd_filename(Path(info.filename).name) is not None
            and _matches_keywords(info.filename, keywords)
        ]
        if not infos:
            raise RuntimeError(f"没有在 CCPD 压缩包中找到可解析图片：{archive}")
        rng = random.Random(seed)
        rng.shuffle(infos)
        if max_images is not None:
            infos = infos[:max_images]

        train_count = 0
        val_count = 0
        val_count_target = max(1, round(len(infos) * val_ratio))
        for index, info in enumerate(infos):
            annotation = parse_ccpd_filename(Path(info.filename).name)
            if annotation is None:
                continue
            split = "val" if index < val_count_target else "train"
            source_name = Path(info.filename).name
            target_stem = f"{Path(source_name).stem}_{index:06d}"
            target_image = output / "images" / split / f"{target_stem}{Path(source_name).suffix.lower()}"
            target_label = output / "labels" / split / f"{target_stem}.txt"

            with zip_file.open(info) as source, target_image.open("wb") as target:
                shutil.copyfileobj(source, target)

            width, height = _read_image_size(target_image)
            target_label.write_text(_bbox_to_yolo_label(annotation["bbox"], width=width, height=height), encoding="utf-8")
            with (output / f"ocr_{split}.txt").open("a", encoding="utf-8") as file:
                file.write(f"images/{split}/{target_image.name} {annotation['plate']}\n")

            if split == "train":
                train_count += 1
            else:
                val_count += 1

    yaml_path = _write_yolo_yaml(output, "plate_ccpd.yaml", ["license_plate"])
    (output / "source.json").write_text(
        json.dumps(
            {
                "type": "ccpd_zip_sample",
                "archive": str(archive),
                "max_images": max_images,
                "val_ratio": val_ratio,
                "seed": seed,
                "include_keywords": keywords,
                "train_images": train_count,
                "val_images": val_count,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return YoloDatasetResult(output, yaml_path, train_count, val_count)


def _import_ccpd_from_tar(
    archive: Path,
    output_dir: str | Path,
    max_images: int | None,
    val_ratio: float,
    include_keywords: list[str] | None,
) -> YoloDatasetResult:
    """从 tar/tar.xz 顺序读取 CCPD，适合 CCPD2019 大包抽取前 N 张。"""

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio 必须在 0 到 1 之间")

    import cv2
    import numpy as np

    output = Path(output_dir)
    _prepare_yolo_dirs(output)
    keywords = [item for item in include_keywords or [] if item]
    total_limit = max_images if max_images is not None else 2_000
    val_count_target = max(1, round(total_limit * val_ratio))
    train_count = 0
    val_count = 0
    imported = 0

    with tarfile.open(archive, mode="r:*") as tar:
        for member in tar:
            if imported >= total_limit:
                break
            if not member.isfile():
                continue
            source_name = Path(member.name).name
            if Path(source_name).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            if not _matches_keywords(member.name, keywords):
                continue
            annotation = parse_ccpd_filename(source_name)
            if annotation is None:
                continue

            source = tar.extractfile(member)
            if source is None:
                continue
            raw = source.read()
            array = np.frombuffer(raw, dtype=np.uint8)
            image = cv2.imdecode(array, cv2.IMREAD_COLOR)
            if image is None:
                continue

            split = "val" if imported < val_count_target else "train"
            target_stem = f"{Path(source_name).stem}_{imported:06d}"
            target_image = output / "images" / split / f"{target_stem}.jpg"
            target_label = output / "labels" / split / f"{target_stem}.txt"
            cv2.imwrite(str(target_image), image)

            height, width = image.shape[:2]
            target_label.write_text(_bbox_to_yolo_label(annotation["bbox"], width=width, height=height), encoding="utf-8")
            with (output / f"ocr_{split}.txt").open("a", encoding="utf-8") as file:
                file.write(f"images/{split}/{target_image.name} {annotation['plate']}\n")

            imported += 1
            if split == "train":
                train_count += 1
            else:
                val_count += 1

    if imported == 0:
        raise RuntimeError(f"没有在 CCPD 压缩包中找到可解析图片：{archive}")

    yaml_path = _write_yolo_yaml(output, "plate_ccpd.yaml", ["license_plate"])
    (output / "source.json").write_text(
        json.dumps(
            {
                "type": "ccpd_tar_sample",
                "archive": str(archive),
                "max_images": max_images,
                "val_ratio": val_ratio,
                "include_keywords": keywords,
                "train_images": train_count,
                "val_images": val_count,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return YoloDatasetResult(output, yaml_path, train_count, val_count)


def extract_video_frames_to_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    split: str = "train",
    target_fps: float = 2.0,
    max_frames: int | None = None,
    prefix: str | None = None,
    classes: list[str] | None = None,
) -> FrameExtractionResult:
    """把视频按固定 FPS 抽帧到 YOLO 数据集 images 目录。"""

    import cv2

    if target_fps <= 0:
        raise ValueError("target_fps 必须大于 0")
    split = _normalize_split(split)
    source = Path(input_path)
    output = Path(output_dir)
    image_dir = output / "images" / split
    label_dir = output / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    if not list(output.glob("*.yaml")) and not list(output.glob("*.yml")):
        _write_yolo_yaml(output, f"{output.name}.yaml", classes or ["license_plate"])

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{source}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    source_fps = source_fps if source_fps > 0 else 25.0
    step = max(1, round(source_fps / target_fps))
    name_prefix = prefix or source.stem
    saved = 0
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % step == 0:
                target = _unique_path(image_dir / f"{_safe_stem(name_prefix)}_{frame_index:08d}.jpg")
                cv2.imwrite(str(target), frame)
                saved += 1
                if max_frames is not None and saved >= max_frames:
                    break
            frame_index += 1
    finally:
        capture.release()

    return FrameExtractionResult(dataset_dir=output, split=split, frames=saved, image_dir=image_dir)


def export_ocr_crops_from_yolo_dataset(
    dataset_dir: str | Path,
    output_dir: str | Path = "datasets/plate_ocr",
    crop_width: int = 160,
    crop_height: int = 48,
    padding_ratio: float = 0.08,
    label_source: str | Path | None = None,
) -> OcrDatasetResult:
    """从 YOLO 车牌检测数据集裁剪 OCR 训练图。

    输入数据集应包含 images/train、labels/train、images/val、labels/val。
    车牌文字来源优先级：
    1. 显式 label_source。
    2. dataset_dir/ocr_train.txt 与 dataset_dir/ocr_val.txt。
    3. CCPD 文件名解析。
    """

    import cv2

    source = Path(dataset_dir)
    output = Path(output_dir)
    manifests = {
        "train": output / "train.txt",
        "val": output / "val.txt",
    }
    for split in ["train", "val"]:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        manifests[split].write_text("", encoding="utf-8")

    charset: set[str] = set()
    counts = {"train": 0, "val": 0}
    explicit_labels = _load_ocr_label_manifest(Path(label_source), source) if label_source else {}

    for split in ["train", "val"]:
        split_labels = dict(explicit_labels)
        split_labels.update(_load_ocr_label_manifest(source / f"ocr_{split}.txt", source))
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        if not image_dir.exists():
            continue

        with manifests[split].open("a", encoding="utf-8") as manifest:
            for image_path in sorted(_iter_images(image_dir)):
                text = _lookup_ocr_label(image_path, source, split_labels)
                if not text:
                    continue
                yolo_label = label_dir / f"{image_path.stem}.txt"
                boxes = _read_yolo_boxes(yolo_label)
                if not boxes:
                    continue
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                height, width = image.shape[:2]
                for box_index, (_, cx, cy, bw, bh) in enumerate(boxes):
                    x1, y1, x2, y2 = _normalized_yolo_to_xyxy(cx, cy, bw, bh, width, height, padding_ratio)
                    crop = image[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    crop = cv2.resize(crop, (crop_width, crop_height), interpolation=cv2.INTER_LINEAR)
                    filename = f"{image_path.stem}_{box_index:02d}.jpg"
                    relative_path = f"images/{split}/{filename}"
                    cv2.imwrite(str(output / relative_path), crop)
                    manifest.write(f"{relative_path} {text}\n")
                    charset.update(text)
                    counts[split] += 1

    charset_path = output / "charset.txt"
    charset_path.write_text("".join(sorted(charset)) + "\n", encoding="utf-8")
    (output / "meta.json").write_text(
        json.dumps(
            {
                "type": "ocr_crops_from_yolo",
                "source_dataset": str(source),
                "crop_width": crop_width,
                "crop_height": crop_height,
                "padding_ratio": padding_ratio,
                "train_images": counts["train"],
                "val_images": counts["val"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return OcrDatasetResult(output, manifests["train"], manifests["val"], charset_path, counts["train"], counts["val"])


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


def _normalize_split(split: str) -> str:
    if split not in {"train", "val"}:
        raise ValueError("split 只能是 train 或 val")
    return split


def _safe_stem(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in value.strip())
    return cleaned or "frame"


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 10_000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"无法生成唯一文件名：{path}")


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


def _make_synthetic_ocr_plate_crop(cv2, np, rng: random.Random, text: str, width: int, height: int):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    plate_color = (rng.randint(160, 230), rng.randint(60, 130), rng.randint(10, 50))
    if rng.random() < 0.25:
        plate_color = (40, rng.randint(130, 210), 45)
    image[:, :] = plate_color

    char_w = width / max(1, len(text))
    template_h = 32
    template_w = 24
    for index, char in enumerate(text):
        template = _render_ocr_template_char(cv2, np, char, template_w, template_h)
        cell_x1 = int(index * char_w)
        cell_x2 = int((index + 1) * char_w)
        target_w = max(1, cell_x2 - cell_x1)
        target_h = min(height, template_h)
        glyph = cv2.resize(template, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        y1 = (height - target_h) // 2
        mask = glyph > 0
        cell = image[y1 : y1 + target_h, cell_x1:cell_x2]
        cell[mask] = (255, 255, 255)

    return image


def _render_ocr_template_char(cv2, np, char: str, char_width: int, char_height: int):
    canvas = np.zeros((char_height, char_width), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = char_height / 34
    thickness = max(1, round(char_height / 22))
    (tw, th), baseline = cv2.getTextSize(char, font, font_scale, thickness)
    x = max(0, (char_width - tw) // 2)
    y = max(th, (char_height + th) // 2 - baseline // 2)
    cv2.putText(canvas, char, (x, y), font, font_scale, 255, thickness, cv2.LINE_AA)
    _, canvas = cv2.threshold(canvas, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return canvas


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


def _read_yolo_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return boxes


def _normalized_yolo_to_xyxy(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    image_width: int,
    image_height: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    pad_w = bw * padding_ratio
    pad_h = bh * padding_ratio
    x1 = int(max(0, (cx - bw / 2 - pad_w) * image_width))
    y1 = int(max(0, (cy - bh / 2 - pad_h) * image_height))
    x2 = int(min(image_width, (cx + bw / 2 + pad_w) * image_width))
    y2 = int(min(image_height, (cy + bh / 2 + pad_h) * image_height))
    return x1, y1, x2, y2


def _load_ocr_label_manifest(path: Path, dataset_dir: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        image_part, text = parts
        image_path = Path(image_part)
        if not image_path.is_absolute():
            image_path = dataset_dir / image_path
        labels[str(image_path.resolve())] = text.strip()
        labels[image_path.name] = text.strip()
    return labels


def _lookup_ocr_label(image_path: Path, dataset_dir: Path, labels: dict[str, str]) -> str | None:
    resolved = str(image_path.resolve())
    if resolved in labels:
        return labels[resolved]
    if image_path.name in labels:
        return labels[image_path.name]
    relative = image_path.resolve().relative_to(dataset_dir.resolve()).as_posix()
    if str(dataset_dir / relative) in labels:
        return labels[str(dataset_dir / relative)]
    parsed = parse_ccpd_filename(image_path.name)
    if parsed is not None:
        return str(parsed["plate"])
    return None


def _matches_keywords(value: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    normalized = value.replace("\\", "/").lower()
    return any(keyword.lower() in normalized for keyword in keywords)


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
