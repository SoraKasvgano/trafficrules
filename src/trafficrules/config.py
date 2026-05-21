from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class StorageConfig:
    events_dir: Path = Path("events")
    clip_seconds_before: int = 5
    clip_seconds_after: int = 5
    hash_algorithm: str = "sha256"
    retention_days: int = 30
    min_free_gb: int = 10


@dataclass(slots=True)
class VideoConfig:
    default_fps: float = 25.0
    preview_width: int = 960
    codec: str = "mp4v"
    camera_source: int | str = 0


@dataclass(slots=True)
class AppConfig:
    storage: StorageConfig = field(default_factory=StorageConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    models: dict[str, Any] = field(default_factory=dict)
    rules: dict[str, Any] = field(default_factory=dict)
    privacy: dict[str, Any] = field(default_factory=dict)
    review: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path = "configs/default.json") -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    storage_raw = raw.get("storage", {})
    storage = StorageConfig(
        events_dir=Path(storage_raw.get("events_dir", "events")),
        clip_seconds_before=int(storage_raw.get("clip_seconds_before", 5)),
        clip_seconds_after=int(storage_raw.get("clip_seconds_after", 5)),
        hash_algorithm=str(storage_raw.get("hash_algorithm", "sha256")),
        retention_days=int(storage_raw.get("retention_days", 30)),
        min_free_gb=int(storage_raw.get("min_free_gb", 10)),
    )
    video_raw = raw.get("video", {})
    video = VideoConfig(
        default_fps=float(video_raw.get("default_fps", 25.0)),
        preview_width=int(video_raw.get("preview_width", 960)),
        codec=str(video_raw.get("codec", "mp4v")),
        camera_source=video_raw.get("camera_source", 0),
    )
    return AppConfig(
        storage=storage,
        video=video,
        models=dict(raw.get("models", {})),
        rules=dict(raw.get("rules", {})),
        privacy=dict(raw.get("privacy", {})),
        review=dict(raw.get("review", {})),
    )
