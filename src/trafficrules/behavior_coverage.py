from __future__ import annotations

from dataclasses import dataclass

from .rule_engine import RuleEngine
from .rules import BEHAVIOR_LABELS
from .violation_catalog import ViolationCatalog


@dataclass(frozen=True, slots=True)
class BehaviorCoverageItem:
    tag: str
    label: str
    code_count: int
    codes: tuple[str, ...]

    @property
    def covered(self) -> bool:
        return self.code_count > 0


def rule_engine_behavior_tags(rule_engine: RuleEngine | None = None) -> list[str]:
    engine = rule_engine or RuleEngine()
    tags = [rule.tag for rule in engine.rules if rule.tag]
    return sorted(dict.fromkeys(tags))


def known_behavior_tags() -> list[str]:
    return sorted(BEHAVIOR_LABELS)


def check_behavior_catalog_coverage(
    catalog: ViolationCatalog,
    behavior_tags: list[str] | None = None,
) -> list[BehaviorCoverageItem]:
    tags = behavior_tags or rule_engine_behavior_tags()
    items: list[BehaviorCoverageItem] = []
    for tag in sorted(dict.fromkeys(tags)):
        matches = catalog.match_behavior_tags([tag])
        items.append(
            BehaviorCoverageItem(
                tag=tag,
                label=BEHAVIOR_LABELS.get(tag, tag),
                code_count=len(matches),
                codes=tuple(code.code for code in matches),
            )
        )
    return items


def uncovered_behavior_tags(items: list[BehaviorCoverageItem]) -> list[str]:
    return [item.tag for item in items if not item.covered]
