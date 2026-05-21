from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class YoloTrainResult:
    run_dir: Path
    best_model: Path
    last_model: Path


def train_yolo_detector(
    data_yaml: str | Path,
    model_path: str = "yolo11n.pt",
    epochs: int = 1,
    image_size: int = 320,
    batch: int = 1,
    device: str = "cpu",
    project: str | Path = "runs/train",
    name: str = "vehicle_demo",
) -> YoloTrainResult:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("未安装 ultralytics，无法训练 YOLO。") from exc

    model = YOLO(model_path)
    result = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch,
        device=device,
        project=str(project),
        name=name,
        workers=0,
        exist_ok=True,
        verbose=False,
    )
    save_dir = Path(result.save_dir)
    return YoloTrainResult(
        run_dir=save_dir,
        best_model=save_dir / "weights" / "best.pt",
        last_model=save_dir / "weights" / "last.pt",
    )

