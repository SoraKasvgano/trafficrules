from __future__ import annotations

from .domain import BehaviorCandidate
from .violation_catalog import ViolationCatalog


BEHAVIOR_LABELS: dict[str, str] = {
    "crossing_solid_line": "压实线或跨越禁止标线",
    "forbidden_marking": "违反禁止标线指示",
    "unsafe_lane_change": "变道影响正常行驶",
    "queue_cutting": "排队缓行时穿插",
    "opposite_lane_overtake": "借道超车或占用对向车道",
    "wrong_way": "逆向行驶",
    "wrong_lane": "不按规定车道行驶",
    "urban_expressway_wrong_lane": "城市快速路不按规定车道行驶",
    "dedicated_lane_use": "违规使用专用车道",
    "red_light_crossing": "疑似违反信号灯通行",
    "signal_violation": "疑似交通信号灯违法",
    "lane_discipline": "车道通行秩序异常",
}


def build_behavior_candidates(
    behavior_tags: list[str],
    confidences: dict[str, float] | None = None,
) -> list[BehaviorCandidate]:
    confidences = confidences or {}
    candidates: list[BehaviorCandidate] = []
    for tag in behavior_tags:
        candidates.append(
            BehaviorCandidate(
                tag=tag,
                label=BEHAVIOR_LABELS.get(tag, tag),
                confidence=float(confidences.get(tag, 1.0)),
                evidence={},
            )
        )
    return candidates


def match_violation_codes(
    behavior_tags: list[str],
    catalog: ViolationCatalog,
):
    return catalog.match_behavior_tags(behavior_tags)

