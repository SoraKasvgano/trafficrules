from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ParsedViolationCode:
    code: str
    title: str
    points: int | None
    fine: int | None
    penalty: str
    behavior_tags: tuple[str, ...]


BEHAVIOR_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("违反禁止标线", ("crossing_solid_line", "forbidden_marking")),
    ("禁止标线", ("crossing_solid_line", "forbidden_marking")),
    ("实线", ("crossing_solid_line", "forbidden_marking")),
    ("不按交通信号灯", ("red_light_crossing", "signal_violation")),
    ("违反道路交通信号灯", ("red_light_crossing", "signal_violation")),
    ("违反交通信号灯", ("red_light_crossing", "signal_violation")),
    ("红灯", ("red_light_crossing", "signal_violation")),
    ("逆向行驶", ("wrong_way",)),
    ("逆行", ("wrong_way",)),
    ("城市快速路上不按规定车道", ("wrong_lane", "urban_expressway_wrong_lane")),
    ("城市快速路不按规定车道", ("wrong_lane", "urban_expressway_wrong_lane")),
    ("不按规定车道", ("wrong_lane", "lane_discipline")),
    ("不按导向车道", ("wrong_lane", "direction_lane_violation")),
    ("专用车道", ("dedicated_lane_use",)),
    ("公交车道", ("dedicated_lane_use", "bus_lane_violation")),
    ("应急车道", ("emergency_lane_use",)),
    ("变更车道", ("unsafe_lane_change",)),
    ("变道", ("unsafe_lane_change",)),
    ("穿插", ("queue_cutting",)),
    ("借道超车", ("opposite_lane_overtake",)),
    ("占用对面车道", ("opposite_lane_overtake",)),
    ("人行横道", ("crosswalk_violation",)),
    ("掉头", ("illegal_u_turn",)),
    ("禁令标志", ("prohibited_sign_violation",)),
    ("禁止通行", ("prohibited_sign_violation",)),
    ("限速", ("speeding",)),
    ("超过规定时速", ("speeding",)),
    ("超速", ("speeding",)),
)


def parse_icauto_violation_codes(html_text: str) -> list[ParsedViolationCode]:
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html_text, flags=re.IGNORECASE | re.DOTALL)
    parsed: list[ParsedViolationCode] = []
    for row in rows:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.IGNORECASE | re.DOTALL)
        if len(cells) < 5:
            continue
        code = _clean_html(cells[0]).upper()
        if not re.fullmatch(r"[0-9A-Z]+", code):
            continue
        title = _clean_html(cells[1])
        parsed.append(
            ParsedViolationCode(
                code=code,
                title=title,
                points=_parse_int_or_none(_clean_html(cells[2])),
                fine=_parse_int_or_none(_clean_html(cells[3])),
                penalty=_clean_html(cells[4]),
                behavior_tags=tuple(_infer_behavior_tags(title)),
            )
        )
    return _dedupe_codes(parsed)


def build_catalog_from_icauto_html(
    html_path: str | Path,
    output_path: str | Path,
    source_url: str = "https://www.icauto.com.cn/weizhang/daima/",
    version: str = "icauto-2026",
) -> Path:
    html_path = Path(html_path)
    output_path = Path(output_path)
    codes = parse_icauto_violation_codes(html_path.read_text(encoding="utf-8"))
    if not codes:
        raise RuntimeError(f"未能从 HTML 解析出违法代码：{html_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "catalog_version": version,
        "source": {
            "name": "icauto 交通违法代码查询页",
            "url": source_url,
            "cached_html": str(html_path),
            "cached_at": date.today().isoformat(),
            "note": "第三方资料，仅作为候选违法代码说明库，实际使用前必须结合官方或地方权威来源复核。",
        },
        "codes": [
            {
                "code": item.code,
                "title": item.title,
                "points": item.points,
                "fine": item.fine,
                "penalty": item.penalty,
                "behavior_tags": list(item.behavior_tags),
                "source_status": "needs_official_review",
            }
            for item in codes
        ],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path


def _clean_html(value: str) -> str:
    text = re.sub(r"<[^>]+>", "", value)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_int_or_none(value: str) -> int | None:
    match = re.search(r"\d+", value.strip())
    return int(match.group(0)) if match else None


def _infer_behavior_tags(title: str) -> list[str]:
    tags: list[str] = []
    for keyword, keyword_tags in BEHAVIOR_KEYWORDS:
        if keyword in title:
            for tag in keyword_tags:
                if tag not in tags:
                    tags.append(tag)
    return tags


def _dedupe_codes(codes: list[ParsedViolationCode]) -> list[ParsedViolationCode]:
    selected: dict[str, ParsedViolationCode] = {}
    for item in codes:
        selected[item.code] = item
    return [selected[code] for code in sorted(selected)]
