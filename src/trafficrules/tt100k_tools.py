from __future__ import annotations

import json
import random
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class TT100KImportResult:
    dataset_dir: Path
    yaml_path: Path
    class_map_path: Path
    train_images: int
    val_images: int
    objects: int
    classes: int


def import_tt100k_dataset(
    archive_path: str | Path,
    output_dir: str | Path = "datasets/tt100k_sign_yolo",
    max_images: int | None = 3000,
    val_ratio: float = 0.2,
    seed: int = 2032,
    min_objects_per_class: int = 20,
    include_categories: list[str] | None = None,
) -> TT100KImportResult:
    """从 TT100K 2021 zip 直接导入交通标志检测数据集。"""

    archive = Path(archive_path)
    output = Path(output_dir)
    with zipfile.ZipFile(archive) as zf:
        annotation_name = _find_annotation(zf)
        raw = json.loads(zf.read(annotation_name).decode("utf-8"))
        images = _annotation_items(raw)
        selected_categories = _select_categories(images, include_categories, min_objects_per_class)
        samples = [item for item in images if _objects_for_item(item, selected_categories)]
        rng = random.Random(seed)
        rng.shuffle(samples)
        if max_images is not None:
            samples = samples[:max_images]
        val_count = _val_count(len(samples), val_ratio)
        val_ids = {str(item.get("id", item.get("path"))) for item in samples[:val_count]}
        class_names = sorted(selected_categories)
        class_to_id = {name: index for index, name in enumerate(class_names)}

        for split in ["train", "val"]:
            (output / "images" / split).mkdir(parents=True, exist_ok=True)
            (output / "labels" / split).mkdir(parents=True, exist_ok=True)

        object_count = 0
        split_counts = {"train": 0, "val": 0}
        for item in samples:
            split = "val" if str(item.get("id", item.get("path"))) in val_ids else "train"
            path = str(item["path"]).replace("\\", "/")
            image_name = _zip_image_name(zf, path)
            if image_name is None:
                continue
            image_bytes = zf.read(image_name)
            width, height = _image_size_from_bytes(image_bytes)
            stem = _safe_stem(path)
            target_image = output / "images" / split / f"{stem}.jpg"
            target_image.write_bytes(image_bytes)
            labels: list[str] = []
            for obj in _objects_for_item(item, selected_categories):
                bbox = obj.get("bbox", {})
                label = _bbox_to_yolo_label(bbox, width, height, class_to_id[str(obj["category"])])
                if label:
                    labels.append(label)
            if not labels:
                target_image.unlink(missing_ok=True)
                continue
            (output / "labels" / split / f"{stem}.txt").write_text("".join(labels), encoding="utf-8")
            object_count += len(labels)
            split_counts[split] += 1

    class_map_path = output / "tt100k_classes.json"
    class_map_path.write_text(
        json.dumps({"names": class_names, "source": str(archive)}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    yaml_path = output / "tt100k_sign_yolo.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {output.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                f"nc: {len(class_names)}",
                "names:",
                *[f"  {index}: {name}" for index, name in enumerate(class_names)],
                "",
            ]
        ),
        encoding="utf-8",
    )
    return TT100KImportResult(
        dataset_dir=output,
        yaml_path=yaml_path,
        class_map_path=class_map_path,
        train_images=split_counts["train"],
        val_images=split_counts["val"],
        objects=object_count,
        classes=len(class_names),
    )


def summarize_tt100k_categories(archive_path: str | Path, top_k: int = 30) -> list[tuple[str, int]]:
    with zipfile.ZipFile(archive_path) as zf:
        raw = json.loads(zf.read(_find_annotation(zf)).decode("utf-8"))
    counts: Counter[str] = Counter()
    for item in _annotation_items(raw):
        for obj in item.get("objects", []):
            category = obj.get("category")
            if category:
                counts[str(category)] += 1
    return counts.most_common(top_k)


def _val_count(sample_count: int, val_ratio: float) -> int:
    if sample_count <= 1 or val_ratio <= 0:
        return 0
    return max(1, int(sample_count * val_ratio))


def _find_annotation(zf: zipfile.ZipFile) -> str:
    for name in zf.namelist():
        if name.endswith("annotations_all.json"):
            return name
    raise FileNotFoundError("TT100K zip 中未找到 annotations_all.json")


def _annotation_items(raw: dict[str, Any]) -> list[dict[str, Any]]:
    imgs = raw.get("imgs", {})
    if isinstance(imgs, dict):
        return list(imgs.values())
    if isinstance(imgs, list):
        return imgs
    return []


def _select_categories(
    images: list[dict[str, Any]],
    include_categories: list[str] | None,
    min_objects_per_class: int,
) -> set[str]:
    if include_categories:
        return {str(item) for item in include_categories}
    counts: Counter[str] = Counter()
    for item in images:
        for obj in item.get("objects", []):
            category = obj.get("category")
            if category:
                counts[str(category)] += 1
    return {category for category, count in counts.items() if count >= min_objects_per_class}


def _objects_for_item(item: dict[str, Any], categories: set[str]) -> list[dict[str, Any]]:
    return [obj for obj in item.get("objects", []) if str(obj.get("category")) in categories]


def _zip_image_name(zf: zipfile.ZipFile, image_path: str) -> str | None:
    normalized = image_path.lstrip("/")
    candidates = [normalized, f"tt100k_2021/{normalized}"]
    names = set(zf.namelist())
    for candidate in candidates:
        if candidate in names:
            return candidate
    return None


def _bbox_to_yolo_label(bbox: dict[str, Any], width: int, height: int, class_id: int) -> str | None:
    try:
        x1 = float(bbox["xmin"])
        y1 = float(bbox["ymin"])
        x2 = float(bbox["xmax"])
        y2 = float(bbox["ymax"])
    except (KeyError, TypeError, ValueError):
        return None
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def _image_size_from_bytes(image_bytes: bytes) -> tuple[int, int]:
    try:
        from PIL import Image
        import io

        with Image.open(io.BytesIO(image_bytes)) as image:
            return image.size
    except Exception:
        return 2048, 2048


def _safe_stem(path: str) -> str:
    return "_".join(part for part in Path(path).with_suffix("").parts if part not in {".", ".."})
