from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .domain import BehaviorCandidate
from .rules import BEHAVIOR_LABELS
from .vision import FrameAnalysis


@dataclass(frozen=True, slots=True)
class RuleResult:
    behavior: BehaviorCandidate
    rule_id: str


class Rule:
    rule_id = "base"
    tag = ""

    def evaluate(self, analyses: list[FrameAnalysis]) -> RuleResult | None:
        raise NotImplementedError

    def _candidate(self, confidence: float, evidence: dict[str, Any]) -> RuleResult:
        return RuleResult(
            behavior=BehaviorCandidate(
                tag=self.tag,
                label=BEHAVIOR_LABELS.get(self.tag, self.tag),
                confidence=confidence,
                evidence=evidence,
            ),
            rule_id=self.rule_id,
        )


class BooleanObservationRule(Rule):
    observation_key = ""
    min_confidence = 0.6

    def evaluate(self, analyses: list[FrameAnalysis]) -> RuleResult | None:
        best: tuple[float, FrameAnalysis, Any] | None = None
        for analysis in analyses:
            observation = analysis.observations.get(self.observation_key)
            if observation is None:
                continue

            if isinstance(observation, dict):
                active = bool(observation.get("active", observation.get("value", False)))
                confidence = float(observation.get("confidence", 1.0))
            else:
                active = bool(observation)
                confidence = 1.0

            if active and confidence >= self.min_confidence:
                if best is None or confidence > best[0]:
                    best = (confidence, analysis, observation)

        if best is None:
            return None

        confidence, analysis, observation = best
        return self._candidate(
            confidence=confidence,
            evidence={
                "observation_key": self.observation_key,
                "frame_index": analysis.frame_index,
                "timestamp_ms": analysis.timestamp_ms,
                "observation": observation,
            },
        )


class CrossingSolidLineRule(BooleanObservationRule):
    rule_id = "rule.crossing_solid_line.v1"
    tag = "crossing_solid_line"
    observation_key = "crossed_solid_line"


class UnsafeLaneChangeRule(BooleanObservationRule):
    rule_id = "rule.unsafe_lane_change.v1"
    tag = "unsafe_lane_change"
    observation_key = "unsafe_lane_change"


class RedLightCrossingRule(BooleanObservationRule):
    rule_id = "rule.red_light_crossing.v1"
    tag = "red_light_crossing"
    observation_key = "red_light_crossing"


class WrongWayRule(BooleanObservationRule):
    rule_id = "rule.wrong_way.v1"
    tag = "wrong_way"
    observation_key = "wrong_way"


class DedicatedLaneUseRule(BooleanObservationRule):
    rule_id = "rule.dedicated_lane_use.v1"
    tag = "dedicated_lane_use"
    observation_key = "dedicated_lane_use"


class WrongLaneRule(BooleanObservationRule):
    rule_id = "rule.wrong_lane.v1"
    tag = "wrong_lane"
    observation_key = "wrong_lane"


class QueueCuttingRule(BooleanObservationRule):
    rule_id = "rule.queue_cutting.v1"
    tag = "queue_cutting"
    observation_key = "queue_cutting"


class RuleEngine:
    def __init__(self, rules: list[Rule] | None = None) -> None:
        self.rules = rules or [
            CrossingSolidLineRule(),
            UnsafeLaneChangeRule(),
            RedLightCrossingRule(),
            WrongWayRule(),
            DedicatedLaneUseRule(),
            WrongLaneRule(),
            QueueCuttingRule(),
        ]

    def evaluate(self, analyses: list[FrameAnalysis]) -> list[BehaviorCandidate]:
        by_tag: dict[str, BehaviorCandidate] = {}
        for rule in self.rules:
            result = rule.evaluate(analyses)
            if result is None:
                continue
            current = by_tag.get(result.behavior.tag)
            if current is None or result.behavior.confidence > current.confidence:
                result.behavior.evidence["rule_id"] = result.rule_id
                by_tag[result.behavior.tag] = result.behavior

        return sorted(by_tag.values(), key=lambda item: item.tag)

