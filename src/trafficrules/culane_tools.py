from __future__ import annotations

import io
import json
import random
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CULaneImportResult:
    dataset_dir: Path
    yaml_path: Path
    polyline_manifest: Path
    train_images: int
    val_images: int
    lanes: int


def import_culane_dataset(
    source_dir: str | Path,
    output_dir: str | Path = "datasets/culane_lane_yolo",
    max_images: int | None = None,
    val_ratio: float = 0.2,
    seed: int = 2031,
    copy_images: bool = True,
    bbox_padding: float = 6.0,
) -> CULaneImportResult:
    """把已解压 CULane 折线标注转换为项目可用的车道线训练数据。"""

    source = Path(source_dir)
    output = Path(output_dir)
    entries = _read_split_entries(source)
    if not entries:
        entries = _discover_images(source)
    if not entries:
        raise FileNotFoundError(f"未找到 CULane 图片或 list 文件：{source}")

    if max_images is not None:
        entries = entries[:max_images]

    entries = _assign_splits(entries, val_ratio=val_ratio, seed=seed)
    writer = _CULaneOutputWriter(output, bbox_padding=bbox_padding)
    with writer:
        for split, relative_image in entries:
            image_path = _resolve_image_path(source, relative_image)
            if not image_path.is_file():
                continue
            line_path = _line_annotation_path(image_path)
            if not line_path.is_file():
                continue
            lanes = _read_lanes_text(line_path.read_text(encoding="utf-8"))
            if not lanes:
                continue
            image_width, image_height = _image_size_from_path(image_path)
            stem = _safe_stem(relative_image)
            if copy_images:
                image_bytes = image_path.read_bytes()
                writer.write_sample(split, stem, image_path.suffix.lower(), image_bytes, relative_image, image_width, image_height, lanes)
            else:
                raise ValueError("copy_images=False 暂不支持统一折线 manifest 输出。")
    return writer.result()


def import_culane_archives(
    archive_dir: str | Path,
    output_dir: str | Path = "datasets/culane_lane_yolo",
    max_images: int | None = 2000,
    val_ratio: float = 0.2,
    seed: int = 2031,
    bbox_padding: float = 6.0,
) -> CULaneImportResult:
    """从 CULane tar.gz 大包直接抽样导入，避免先完整解压。"""

    archive_root = Path(archive_dir)
    archives = sorted(archive_root.glob("*.tar.gz"))
    if not archives:
        raise FileNotFoundError(f"未找到 CULane tar.gz：{archive_root}")

    candidates: list[tuple[Path, str, str]] = []
    for archive in archives:
        with tarfile.open(archive, "r:gz") as tar:
            names = set(tar.getnames())
            for name in names:
                if not name.endswith(".jpg"):
                    continue
                line_name = str(Path(name).with_suffix(".lines.txt")).replace("\\", "/")
                if line_name in names:
                    candidates.append((archive, name, line_name))
    if not candidates:
        raise FileNotFoundError(f"CULane tar.gz 内未找到 jpg + lines.txt 配对：{archive_root}")

    rng = random.Random(seed)
    rng.shuffle(candidates)
    if max_images is not None:
        candidates = candidates[:max_images]
    val_count = max(1, int(len(candidates) * val_ratio)) if len(candidates) > 1 else 0
    val_keys = {(archive.name, image_name) for archive, image_name, _ in candidates[:val_count]}

    writer = _CULaneOutputWriter(Path(output_dir), bbox_padding=bbox_padding)
    grouped: dict[Path, list[tuple[str, str, str]]] = {}
    for archive, image_name, line_name in candidates:
        split = "val" if (archive.name, image_name) in val_keys else "train"
        grouped.setdefault(archive, []).append((split, image_name, line_name))

    with writer:
        for archive, items in grouped.items():
            print(f"读取 CULane 压缩包：{archive.name}，样本 {len(items)}")
            with tarfile.open(archive, "r:gz") as tar:
                for split, image_name, line_name in items:
                    line_member = tar.extractfile(line_name)
                    image_member = tar.extractfile(image_name)
                    if line_member is None or image_member is None:
                        continue
                    lanes = _read_lanes_text(line_member.read().decode("utf-8", errors="ignore"))
                    if not lanes:
                        continue
                    image_bytes = image_member.read()
                    image_width, image_height = _image_size_from_bytes(image_bytes)
                    stem = _safe_stem(image_name)
                    writer.write_sample(split, stem, ".jpg", image_bytes, image_name, image_width, image_height, lanes)
    return writer.result()


class _CULaneOutputWriter:
    def __init__(self, output: Path, bbox_padding: float) -> None:
        self.output = output
        self.bbox_padding = bbox_padding
        self.polyline_manifest = output / "lane_polylines.jsonl"
        self.lane_count = 0
        self.split_counts = {"train": 0, "val": 0}
        self._polyline_file = None

    def __enter__(self) -> "_CULaneOutputWriter":
        for split in ["train", "val"]:
            (self.output / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.output / "labels" / split).mkdir(parents=True, exist_ok=True)
        self._polyline_file = self.polyline_manifest.open("w", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._polyline_file is not None:
            self._polyline_file.close()
        self._write_yaml()

    def write_sample(
        self,
        split: str,
        stem: str,
        suffix: str,
        image_bytes: bytes,
        source_image: str,
        image_width: int,
        image_height: int,
        lanes: list[list[tuple[float, float]]],
    ) -> None:
        target_image = self.output / "images" / split / f"{stem}{suffix}"
        target_image.write_bytes(image_bytes)
        lane_labels: list[str] = []
        polylines: list[list[dict[str, float]]] = []
        for lane in lanes:
            bbox = _bbox_from_points(lane, image_width, image_height, self.bbox_padding)
            lane_labels.append(_bbox_to_yolo_label(bbox, image_width, image_height, class_id=0))
            polylines.append([{"x": x, "y": y} for x, y in lane])
            self.lane_count += 1
        label_path = self.output / "labels" / split / f"{stem}.txt"
        label_path.write_text("".join(lane_labels), encoding="utf-8")
        assert self._polyline_file is not None
        self._polyline_file.write(
            json.dumps(
                {
                    "image": str(target_image.relative_to(self.output)).replace("\\", "/"),
                    "source_image": _normalize_relative_path(source_image),
                    "split": split,
                    "width": image_width,
                    "height": image_height,
                    "lanes": polylines,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        self.split_counts[split] += 1

    def result(self) -> CULaneImportResult:
        return CULaneImportResult(
            dataset_dir=self.output,
            yaml_path=self.output / "culane_lane_yolo.yaml",
            polyline_manifest=self.polyline_manifest,
            train_images=self.split_counts["train"],
            val_images=self.split_counts["val"],
            lanes=self.lane_count,
        )

    def _write_yaml(self) -> None:
        yaml_path = self.output / "culane_lane_yolo.yaml"
        yaml_path.write_text(
            "\n".join(
                [
                    f"path: {self.output.resolve().as_posix()}",
                    "train: images/train",
                    "val: images/val",
                    "nc: 1",
                    "names: ['lane_line']",
                    "",
                ]
            ),
            encoding="utf-8",
        )


def _assign_splits(entries: list[tuple[str, str]], val_ratio: float, seed: int) -> list[tuple[str, str]]:
    if any(split == "val" for split, _ in entries):
        return entries
    rng = random.Random(seed)
    shuffled = list(entries)
    rng.shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
    val_paths = {path for _, path in shuffled[:val_count]}
    return [("val" if path in val_paths else "train", path) for _, path in entries]


def _read_split_entries(source: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    split_files = [
        ("train", source / "list" / "train_gt.txt"),
        ("val", source / "list" / "val_gt.txt"),
        ("train", source / "list" / "train.txt"),
        ("val", source / "list" / "val.txt"),
    ]
    for split, path in split_files:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split()
                if not parts:
                    continue
                entries.append((split, parts[0]))
    return entries


def _discover_images(source: Path) -> list[tuple[str, str]]:
    images = sorted(path for path in source.rglob("*.jpg") if _line_annotation_path(path).is_file())
    return [("train", str(path.relative_to(source)).replace("\\", "/")) for path in images]


def _resolve_image_path(source: Path, relative_image: str) -> Path:
    cleaned = relative_image.replace("\\", "/").lstrip("/")
    return source / cleaned


def _line_annotation_path(image_path: Path) -> Path:
    return image_path.with_suffix(".lines.txt")


def _read_lanes_text(text: str) -> list[list[tuple[float, float]]]:
    lanes: list[list[tuple[float, float]]] = []
    for line in text.splitlines():
        values = [float(value) for value in line.strip().split()]
        if len(values) < 4:
            continue
        points = [(values[index], values[index + 1]) for index in range(0, len(values) - 1, 2)]
        if len(points) >= 2:
            lanes.append(points)
    return lanes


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


def _image_size_from_path(image_path: Path) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(image_path) as image:
            return image.size
    except Exception:
        return 1640, 590


def _image_size_from_bytes(image_bytes: bytes) -> tuple[int, int]:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as image:
            return image.size
    except Exception:
        return 1640, 590


def _safe_stem(relative_image: str) -> str:
    return "_".join(part for part in Path(_normalize_relative_path(relative_image)).with_suffix("").parts if part not in {".", ".."})


def _normalize_relative_path(value: str) -> str:
    return value.replace("\\", "/").lstrip("/")