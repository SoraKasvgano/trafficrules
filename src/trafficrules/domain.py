from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class BehaviorCandidate:
    tag: str
    label: str
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ViolationCode:
    code: str
    title: str
    points: int | None
    fine: int | None
    source_status: str
    matched_behavior_tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvidenceEvent:
    event_id: str
    occurred_at: datetime
    plate: str
    plate_confidence: float
    behaviors: list[BehaviorCandidate]
    violation_codes: list[ViolationCode]
    model_versions: dict[str, str] = field(default_factory=dict)
    evidence_files: dict[str, str] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    review_status: str = "pending"
    notes: str = "自动生成的疑似事件，需人工复核。"


def event_to_dict(event: EvidenceEvent) -> dict[str, Any]:
    data = asdict(event)
    data["occurred_at"] = event.occurred_at.isoformat()
    return data
