from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping

from .domain import EvidenceEvent
from .event_archive import ArchiveResult, EventArchive, new_event_id
from .rules import build_behavior_candidates, match_violation_codes
from .violation_catalog import ViolationCatalog


class TrafficRulesPipeline:
    def __init__(self, catalog: ViolationCatalog, archive: EventArchive) -> None:
        self.catalog = catalog
        self.archive = archive

    def create_manual_event(
        self,
        plate: str,
        behavior_tags: list[str],
        plate_confidence: float = 1.0,
        behavior_confidences: dict[str, float] | None = None,
        model_versions: dict[str, str] | None = None,
        assets: Mapping[str, str | Path] | None = None,
        source: dict | None = None,
        occurred_at: datetime | None = None,
    ) -> ArchiveResult:
        occurred_at = occurred_at or datetime.now().astimezone()
        behaviors = build_behavior_candidates(behavior_tags, behavior_confidences)
        violation_codes = match_violation_codes(behavior_tags, self.catalog)
        event_source = dict(source or {})
        event_source["violation_catalog"] = {
            "version": self.catalog.version,
            "source": self.catalog.source,
        }
        event = EvidenceEvent(
            event_id=new_event_id(occurred_at),
            occurred_at=occurred_at,
            plate=plate,
            plate_confidence=plate_confidence,
            behaviors=behaviors,
            violation_codes=violation_codes,
            model_versions=model_versions or {},
            source=event_source,
        )
        return self.archive.save_event(event, assets=assets)
