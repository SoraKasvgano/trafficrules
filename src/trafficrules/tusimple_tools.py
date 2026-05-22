from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class TuSimpleImportResult:
    dataset_dir: Path
    yaml_path: Path
    polyline_manifest: Path
    train_images: int
    val_images: int
    lanes: int


def import_tusimple_lane_dataset(
    source_dir: str | Path,
    output_dir: str | Path = "datasets/tusimple_lane_yolo",
    val_ratio: float = 0.2,
    max_images: int | None = None,
    seed: int = 2030,
    copy_images: bool = True,
    bbox_padding: float = 6.0,
) -> TuSimpleImportResult:
    """把 TuSimple Lane 原始折线标注转换为项目可消费的数据集。

    TuSimple 的标注是每张图若干条车道线折线点，不是常规检测框。
    本函数会同时输出：
    - YOLO `lane_line` 框标注，用于第一阶段道路语义检测烟测。
    - `lane_polylines.jsonl`，保留原始折线点，后续可训练车道线/分割模型。
    """

    source = Path(source_dir)
    output = Path(output_dir)
    label_files = sorted(source.glob("label_data_*.json"))
    if not label_files:
        raise FileNotFoundError(f"未找到 TuSimple label_data_*.json：{source}")

    samples = _read_samples(label_files, source)
    if max_images is not None:
        samples = samples[:max_images]
    if not samples:
        raise RuntimeError(f"TuSimple 标注为空：{source}")

    rng = random.Random(seed)
    rng.shuffle(samples)
    val_count = max(1, int(len(samples) * val_ratio)) if len(samples) > 1 else 0
    val_ids = {sample["raw_file"] for sample in samples[:val_count]}

    for split in ["train", "val"]:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    polyline_manifest = output / "lane_polylines.jsonl"
    lane_count = 0
    split_counts = {"train": 0, "val": 0}
    with polyline_manifest.open("w", encoding="utf-8") as polyline_file:
        for sample in samples:
            split = "val" if sample["raw_file"] in val_ids else "train"
            image_path = source / sample["raw_file"]
            if not image_path.is_file():
                continue

            image_width, image_height = _image_size(image_path, sample)
            stem = _safe_stem(sample["raw_file"])
            target_image = output / "images" / split / f"{stem}{image_path.suffix.lower()}"
            if copy_images:
                shutil.copy2(image_path, target_image)
            else:
                target_image.write_text(str(image_path.resolve()), encoding="utf-8")

            lane_labels: list[str] = []
            polylines: list[list[dict[str, float]]] = []
            for lane in sample.get("lanes", []):
                points = _lane_points(lane, sample.get("h_samples", []))
                if len(points) < 2:
                    continue
                bbox = _bbox_from_points(points, image_width, image_height, bbox_padding)
                lane_labels.append(_bbox_to_yolo_label(bbox, image_width, image_height, class_id=0))
                polylines.append([{"x": x, "y": y} for x, y in points])
                lane_count += 1

            if not lane_labels:
                target_image.unlink(missing_ok=True)
                continue
            label_path = output / "labels" / split / f"{stem}.txt"
            label_path.write_text("".join(lane_labels), encoding="utf-8")
            polyline_file.write(
                json.dumps(
                    {
                        "image": str(target_image.relative_to(output)).replace("\\", "/"),
                        "source_image": sample["raw_file"],
                        "split": split,
                        "width": image_width,
                        "height": image_height,
                        "lanes": polylines,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            split_counts[split] += 1

    yaml_path = output / "tusimple_lane_yolo.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names: ['lane_line']",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return TuSimpleImportResult(
        dataset_dir=output,
        yaml_path=yaml_path,
        polyline_manifest=polyline_manifest,
        train_images=split_counts["train"],
        val_images=split_counts["val"],
        lanes=lane_count,
    )


def _read_samples(label_files: list[Path], source: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for label_file in label_files:
        with label_file.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if "raw_file" in item and (source / item["raw_file"]).is_file():
                    samples.append(item)
    return samples


def _lane_points(lane: list[int | float], h_samples: list[int | float]) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for x, y in zip(lane, h_samples):
        x_value = float(x)
        if x_value < 0:
            continue
        points.append((x_value, float(y)))
    return points


def _bbox_from_points(
    points: list[tuple[float, float]],
    width: int,
    height: int,
    padding: float,
) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x1 = max(0.0, min(xs) - padding)
    y1 = max(0.0, min(ys) - padding)
    x2 = min(float(width), max(xs) + padding)
    y2 = min(float(height), max(ys) + padding)
    return x1, y1, x2, y2


def _bbox_to_yolo_label(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
    class_id: int,
) -> str:
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = max(1.0, x2 - x1) / width
    bh = max(1.0, y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def _image_size(image_path: Path, sample: dict[str, Any]) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            return image.size
    except Exception:
        # TuSimple 原始图通常是 1280x720；若没有 Pillow，用样本默认值兜底。
        return int(sample.get("width", 1280)), int(sample.get("height", 720))


def _safe_stem(raw_file: str) -> str:
    return "_".join(part for part in Path(raw_file).with_suffix("").parts if part not in {".", ".."})