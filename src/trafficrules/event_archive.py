from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping

from .domain import EvidenceEvent, event_to_dict


DEFAULT_ASSET_NAMES: dict[str, str] = {
    "img_before": "img_before.jpg",
    "img_trigger": "img_trigger.jpg",
    "img_after": "img_after.jpg",
    "plate_crop": "plate_crop.jpg",
    "raw_video": "raw_before_after.mp4",
    "annotated_video": "annotated.mp4",
}


@dataclass(frozen=True, slots=True)
class ArchiveResult:
    event_dir: Path
    metadata_path: Path
    hash_path: Path


def new_event_id(now: datetime | None = None) -> str:
    now = now or datetime.now().astimezone()
    suffix = uuid.uuid4().hex[:6].upper()
    return f"EVT_{now:%Y%m%d_%H%M%S}_{suffix}"


def safe_path_part(value: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", value, flags=re.UNICODE).strip("_")
    return cleaned or "UNKNOWN"


class EventArchive:
    def __init__(self, root: str | Path = "events", hash_algorithm: str = "sha256") -> None:
        self.root = Path(root)
        self.hash_algorithm = hash_algorithm

    def save_event(
        self,
        event: EvidenceEvent,
        assets: Mapping[str, str | Path] | None = None,
    ) -> ArchiveResult:
        event_dir = self._event_dir(event)
        event_dir.mkdir(parents=True, exist_ok=False)

        if assets:
            event.evidence_files.update(self._copy_assets(event_dir, assets))

        metadata_path = event_dir / "meta.json"
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(event_to_dict(event), file, ensure_ascii=False, indent=2)

        hash_path = event_dir / "hash.txt"
        self._write_hashes(event_dir, hash_path)
        return ArchiveResult(event_dir=event_dir, metadata_path=metadata_path, hash_path=hash_path)

    def _event_dir(self, event: EvidenceEvent) -> Path:
        date_dir = event.occurred_at.strftime("%Y-%m-%d")
        plate_part = safe_path_part(event.plate)
        return self.root / date_dir / f"{event.event_id}_{plate_part}"

    def _copy_assets(
        self,
        event_dir: Path,
        assets: Mapping[str, str | Path],
    ) -> dict[str, str]:
        copied: dict[str, str] = {}
        for slot, source in assets.items():
            source_path = Path(source)
            if not source_path.is_file():
                raise FileNotFoundError(f"证据文件不存在：{source_path}")
            target_name = DEFAULT_ASSET_NAMES.get(slot, f"{safe_path_part(slot)}{source_path.suffix}")
            target_path = event_dir / target_name
            shutil.copy2(source_path, target_path)
            copied[slot] = target_name
        return copied

    def _write_hashes(self, event_dir: Path, hash_path: Path) -> None:
        lines: list[str] = []
        for path in sorted(item for item in event_dir.iterdir() if item.is_file() and item.name != hash_path.name):
            digest = self._hash_file(path)
            lines.append(f"{self.hash_algorithm}  {digest}  {path.name}")

        with hash_path.open("w", encoding="utf-8") as file:
            file.write("\n".join(lines))
            if lines:
                file.write("\n")

    def _hash_file(self, path: Path) -> str:
        hasher = hashlib.new(self.hash_algorithm)
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

