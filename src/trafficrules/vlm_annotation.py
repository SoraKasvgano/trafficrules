from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "qwen3.5-vl-4b-instruct"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_TIMEOUT_SECONDS = 90
DEFAULT_MIN_CONFIDENCE = 0.25


@dataclass(frozen=True, slots=True)
class VlmAnnotationConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""
    api_key_env: str = DEFAULT_API_KEY_ENV
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    prompt: str = ""

    @property
    def resolved_api_key(self) -> str:
        return self.api_key or os.environ.get(self.api_key_env, "")


class OpenAICompatibleVlmAnnotator:
    """调用 OpenAI 兼容视觉接口生成 YOLO 预标注。"""

    def __init__(self, config: VlmAnnotationConfig) -> None:
        self.config = config

    def annotate_image(self, image_path: str | Path, classes: list[str]) -> list[dict[str, float | int]]:
        path = Path(image_path)
        width, height = _read_image_size(path)
        payload = self._build_payload(path, classes)
        response = self._post_chat_completions(payload)
        content = _extract_message_content(response)
        return parse_vlm_labels(content, classes=classes, width=width, height=height, min_confidence=self.config.min_confidence)

    def _build_payload(self, image_path: Path, classes: list[str]) -> dict[str, Any]:
        class_text = ", ".join(f"{index}:{name}" for index, name in enumerate(classes))
        prompt = self.config.prompt or (
            "你是严谨的交通视觉数据标注助手。请只标注图中真实可见、边界清晰的目标。"
            "输出必须是 JSON，不要 Markdown，不要解释。"
        )
        user_text = (
            f"需要标注的类别是：{class_text}。\n"
            "请返回原图像素坐标，格式严格为："
            '{"boxes":[{"class_id":0,"class_name":"license_plate","confidence":0.9,'
            '"bbox_xyxy":[x1,y1,x2,y2]}]}。\n'
            "如果没有足够把握，返回 {\"boxes\":[]}。"
        )
        return {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": _image_to_data_url(image_path)}},
                    ],
                },
            ],
            "temperature": 0,
            "max_tokens": 1200,
        }

    def _post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = self.config.resolved_api_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM 接口返回 HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接 VLM 接口：{url}，{exc.reason}") from exc


def load_vlm_config(path: str | Path = "configs/training_ui.json") -> VlmAnnotationConfig:
    config_path = Path(path)
    if not config_path.exists():
        return VlmAnnotationConfig()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    vlm = data.get("vlm", data)
    return VlmAnnotationConfig(
        base_url=str(vlm.get("base_url", DEFAULT_BASE_URL)),
        model=str(vlm.get("model", DEFAULT_MODEL)),
        api_key=str(vlm.get("api_key", "")),
        api_key_env=str(vlm.get("api_key_env", DEFAULT_API_KEY_ENV)),
        timeout_seconds=int(vlm.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        min_confidence=float(vlm.get("min_confidence", DEFAULT_MIN_CONFIDENCE)),
        prompt=str(vlm.get("prompt", "")),
    )


def parse_vlm_labels(
    content: str,
    classes: list[str],
    width: int,
    height: int,
    min_confidence: float = 0.25,
) -> list[dict[str, float | int]]:
    data = _parse_json_from_text(content)
    boxes = data if isinstance(data, list) else data.get("boxes", [])
    labels: list[dict[str, float | int]] = []
    for item in boxes:
        if not isinstance(item, dict):
            continue
        confidence = float(item.get("confidence", item.get("score", 1.0)))
        if confidence < min_confidence:
            continue
        class_id = _resolve_class_id(item, classes)
        if class_id is None:
            continue
        bbox = _extract_bbox(item)
        if bbox is None:
            continue
        labels.append(_bbox_to_normalized_label(class_id, bbox, width=width, height=height))
    return labels


def _parse_json_from_text(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start_candidates = [index for index in [stripped.find("{"), stripped.find("[")] if index >= 0]
        if not start_candidates:
            raise
        start = min(start_candidates)
        end = max(stripped.rfind("}"), stripped.rfind("]"))
        if end <= start:
            raise
        return json.loads(stripped[start : end + 1])


def _resolve_class_id(item: dict[str, Any], classes: list[str]) -> int | None:
    raw_id = item.get("class_id", item.get("class"))
    if isinstance(raw_id, int) and 0 <= raw_id < len(classes):
        return raw_id
    if isinstance(raw_id, str) and raw_id.isdigit():
        class_id = int(raw_id)
        if 0 <= class_id < len(classes):
            return class_id

    raw_name = str(item.get("class_name", item.get("label", item.get("name", "")))).strip()
    if raw_name in classes:
        return classes.index(raw_name)
    normalized = raw_name.lower().replace(" ", "_")
    for index, name in enumerate(classes):
        if normalized == name.lower().replace(" ", "_"):
            return index
    return 0 if len(classes) == 1 and not raw_name else None


def _extract_bbox(item: dict[str, Any]) -> tuple[float, float, float, float] | None:
    for key in ["bbox_xyxy", "box_xyxy", "bbox", "box"]:
        value = item.get(key)
        if isinstance(value, list) and len(value) >= 4:
            return tuple(float(number) for number in value[:4])  # type: ignore[return-value]
    if all(key in item for key in ["x1", "y1", "x2", "y2"]):
        return float(item["x1"]), float(item["y1"]), float(item["x2"]), float(item["y2"])
    return None


def _bbox_to_normalized_label(
    class_id: int,
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> dict[str, float | int]:
    x1, y1, x2, y2 = bbox
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    else:
        nx1, ny1, nx2, ny2 = x1 / width, y1 / height, x2 / width, y2 / height
    nx1, nx2 = sorted((_clamp(nx1), _clamp(nx2)))
    ny1, ny2 = sorted((_clamp(ny1), _clamp(ny2)))
    return {
        "class_id": class_id,
        "cx": (nx1 + nx2) / 2,
        "cy": (ny1 + ny2) / 2,
        "w": nx2 - nx1,
        "h": ny2 - ny1,
    }


def _extract_message_content(response: dict[str, Any]) -> str:
    choices = response.get("choices", [])
    if not choices:
        raise RuntimeError("VLM 接口没有返回 choices")
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, list):
        return "\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return str(content)


def _image_to_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _read_image_size(path: Path) -> tuple[int, int]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("自动标注需要 opencv-python 读取图片尺寸。") from exc
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"无法读取图片：{path}")
    height, width = image.shape[:2]
    return width, height


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
