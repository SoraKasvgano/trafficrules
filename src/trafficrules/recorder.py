from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping

from .domain import EvidenceEvent
from .event_archive import ArchiveResult, EventArchive, new_event_id
from .multi_object import VehicleEventCandidate
from .violation_catalog import ViolationCatalog


class EvidenceRecorder:
    def __init__(self, catalog: ViolationCatalog, archive: EventArchive) -> None:
        self.catalog = catalog
        self.archive = archive

    def record_candidate(
        self,
        candidate: VehicleEventCandidate,
        assets: Mapping[str, str | Path] | None = None,
        model_versions: dict[str, str] | None = None,
        source: dict | None = None,
        occurred_at: datetime | None = None,
    ) -> ArchiveResult:
        occurred_at = occurred_at or datetime.now().astimezone()
        event_source = dict(source or {})
        event_source["track"] = {
            "track_id": candidate.track_id,
            "trigger_timestamp_ms": candidate.trigger_timestamp_ms,
            "evidence": candidate.evidence,
        }
        event_source["violation_catalog"] = {
            "version": self.catalog.version,
            "source": self.catalog.source,
        }

        event = EvidenceEvent(
            event_id=new_event_id(occurred_at),
            occurred_at=occurred_at,
            plate=candidate.plate,
            plate_confidence=candidate.plate_confidence,
            behaviors=candidate.behaviors,
            violation_codes=candidate.violation_codes,
            model_versions=model_versions or {},
            source=event_source,
        )
        return self.archive.save_event(event, assets=assets)

