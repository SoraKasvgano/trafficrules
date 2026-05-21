from __future__ import annotations

from pathlib import Path

from .config import AppConfig
from .event_archive import EventArchive
from .pipeline import TrafficRulesPipeline
from .video import OpenCVClipExporter, OpenCVVideoSource, collect_manual_trigger_clip
from .violation_catalog import ViolationCatalog


def process_video_file_manual_trigger(
    input_path: str | Path,
    trigger_second: float,
    plate: str,
    behavior_tags: list[str],
    config: AppConfig,
    catalog: ViolationCatalog,
) -> Path:
    source = OpenCVVideoSource(str(input_path), default_fps=config.video.default_fps)
    try:
        clip = collect_manual_trigger_clip(
            frames=iter(source),
            fps=source.fps,
            trigger_second=trigger_second,
            before_seconds=config.storage.clip_seconds_before,
            after_seconds=config.storage.clip_seconds_after,
        )
        exporter = OpenCVClipExporter(
            fps=source.fps,
            codec=config.video.codec,
            preview_width=config.video.preview_width,
        )
        assets = exporter.export(clip=clip, behavior_tags=behavior_tags, plate=plate)
    finally:
        source.close()

    archive = EventArchive(root=config.storage.events_dir, hash_algorithm=config.storage.hash_algorithm)
    pipeline = TrafficRulesPipeline(catalog=catalog, archive=archive)
    result = pipeline.create_manual_event(
        plate=plate,
        behavior_tags=behavior_tags,
        assets=assets,
        model_versions={
            name: str(value.get("version", "unconfigured"))
            for name, value in config.models.items()
            if isinstance(value, dict)
        },
        source={
            "type": "video_file",
            "path": str(input_path),
            "trigger_second": trigger_second,
            "clip_seconds_before": config.storage.clip_seconds_before,
            "clip_seconds_after": config.storage.clip_seconds_after,
        },
    )
    return result.event_dir


def process_camera_manual_trigger(
    camera_source: int | str,
    trigger_second: float,
    plate: str,
    behavior_tags: list[str],
    config: AppConfig,
    catalog: ViolationCatalog,
) -> Path:
    source = OpenCVVideoSource(camera_source, default_fps=config.video.default_fps)
    try:
        clip = collect_manual_trigger_clip(
            frames=iter(source),
            fps=source.fps,
            trigger_second=trigger_second,
            before_seconds=config.storage.clip_seconds_before,
            after_seconds=config.storage.clip_seconds_after,
        )
        exporter = OpenCVClipExporter(
            fps=source.fps,
            codec=config.video.codec,
            preview_width=config.video.preview_width,
        )
        assets = exporter.export(clip=clip, behavior_tags=behavior_tags, plate=plate)
    finally:
        source.close()

    archive = EventArchive(root=config.storage.events_dir, hash_algorithm=config.storage.hash_algorithm)
    pipeline = TrafficRulesPipeline(catalog=catalog, archive=archive)
    result = pipeline.create_manual_event(
        plate=plate,
        behavior_tags=behavior_tags,
        assets=assets,
        model_versions={
            name: str(value.get("version", "unconfigured"))
            for name, value in config.models.items()
            if isinstance(value, dict)
        },
        source={
            "type": "camera",
            "source": str(camera_source),
            "trigger_second": trigger_second,
            "clip_seconds_before": config.storage.clip_seconds_before,
            "clip_seconds_after": config.storage.clip_seconds_after,
        },
    )
    return result.event_dir
