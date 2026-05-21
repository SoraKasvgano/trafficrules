from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .domain import ViolationCode


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    code: str
    title: str
    points: int | None
    fine: int | None
    behavior_tags: tuple[str, ...]
    source_status: str


class ViolationCatalog:
    def __init__(self, entries: list[CatalogEntry], source: dict[str, str], version: str) -> None:
        self.entries = entries
        self.source = source
        self.version = version

    @classmethod
    def load(cls, path: str | Path = "data/violation_codes.json") -> "ViolationCatalog":
        catalog_path = Path(path)
        with catalog_path.open("r", encoding="utf-8") as file:
            raw = json.load(file)

        entries = [
            CatalogEntry(
                code=str(item["code"]),
                title=str(item["title"]),
                points=item.get("points"),
                fine=item.get("fine"),
                behavior_tags=tuple(item.get("behavior_tags", [])),
                source_status=str(item.get("source_status", "unknown")),
            )
            for item in raw.get("codes", [])
        ]
        return cls(entries=entries, source=dict(raw.get("source", {})), version=str(raw.get("catalog_version", "unknown")))

    def match_behavior_tags(self, behavior_tags: list[str]) -> list[ViolationCode]:
        selected_tags = set(behavior_tags)
        matches: dict[str, ViolationCode] = {}

        for entry in self.entries:
            matched_tags = sorted(selected_tags.intersection(entry.behavior_tags))
            if not matched_tags:
                continue
            matches[entry.code] = ViolationCode(
                code=entry.code,
                title=entry.title,
                points=entry.points,
                fine=entry.fine,
                source_status=entry.source_status,
                matched_behavior_tags=matched_tags,
            )

        return sorted(matches.values(), key=lambda item: item.code)

    def list_codes(self) -> list[CatalogEntry]:
        return sorted(self.entries, key=lambda item: item.code)
