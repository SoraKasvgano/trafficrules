from __future__ import annotations

import html
import json
import urllib.parse
import zipfile
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class EventRecord:
    event_dir: Path
    metadata_path: Path
    metadata: dict[str, Any]


class EventStore:
    def __init__(self, root: str | Path = "events") -> None:
        self.root = Path(root).resolve()

    def list_events(
        self,
        date: str | None = None,
        plate: str | None = None,
        status: str | None = None,
        behavior: str | None = None,
    ) -> list[EventRecord]:
        records: list[EventRecord] = []
        if not self.root.exists():
            return records

        pattern = f"{date}/*/meta.json" if date else "*/*/meta.json"
        for metadata_path in sorted(self.root.glob(pattern), reverse=True):
            metadata = self._load_json(metadata_path)
            if plate and plate not in str(metadata.get("plate", "")):
                continue
            if status and status != str(metadata.get("review_status", "")):
                continue
            if behavior:
                tags = {str(item.get("tag", "")) for item in metadata.get("behaviors", [])}
                if behavior not in tags:
                    continue
            records.append(EventRecord(metadata_path.parent, metadata_path, metadata))
        return records

    def get_event(self, relative_dir: str) -> EventRecord:
        event_dir = self._resolve_event_dir(relative_dir)
        metadata_path = event_dir / "meta.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"未找到事件元数据：{metadata_path}")
        return EventRecord(event_dir, metadata_path, self._load_json(metadata_path))

    def update_event(
        self,
        relative_dir: str,
        plate: str | None = None,
        review_status: str | None = None,
        notes: str | None = None,
        behaviors_json: str | None = None,
        violation_codes_json: str | None = None,
    ) -> EventRecord:
        record = self.get_event(relative_dir)
        metadata = record.metadata
        if plate is not None:
            metadata["plate"] = plate.strip()
        if review_status is not None:
            metadata["review_status"] = review_status.strip()
        if notes is not None:
            metadata["notes"] = notes.strip()
        if behaviors_json is not None:
            metadata["behaviors"] = json.loads(behaviors_json)
        if violation_codes_json is not None:
            metadata["violation_codes"] = json.loads(violation_codes_json)

        with record.metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)
        return EventRecord(record.event_dir, record.metadata_path, metadata)

    def export_event(self, relative_dir: str, output_zip: str | Path) -> Path:
        record = self.get_event(relative_dir)
        output_path = Path(output_zip)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(item for item in record.event_dir.iterdir() if item.is_file()):
                archive.write(path, arcname=path.name)
        return output_path

    def relative_event_dir(self, event_dir: Path) -> str:
        return str(event_dir.resolve().relative_to(self.root)).replace("\\", "/")

    def _resolve_event_dir(self, relative_dir: str) -> Path:
        candidate = (self.root / relative_dir).resolve()
        if not str(candidate).startswith(str(self.root)):
            raise PermissionError("事件路径越界")
        return candidate

    def _load_json(self, path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)


class ReviewHandler(BaseHTTPRequestHandler):
    store: EventStore

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                self._send_html(self._render_index(params))
            elif parsed.path == "/event":
                relative_dir = params.get("dir", [""])[0]
                self._send_html(self._render_event(relative_dir))
            elif parsed.path == "/media":
                self._send_media(params)
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "未找到页面")
        except Exception as exc:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/event/update":
            self.send_error(HTTPStatus.NOT_FOUND, "未找到页面")
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        params = urllib.parse.parse_qs(body)
        relative_dir = params.get("dir", [""])[0]
        self.store.update_event(
            relative_dir=relative_dir,
            plate=params.get("plate", [""])[0],
            review_status=params.get("review_status", ["pending"])[0],
            notes=params.get("notes", [""])[0],
            behaviors_json=params.get("behaviors_json", [None])[0],
            violation_codes_json=params.get("violation_codes_json", [None])[0],
        )
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", f"/event?dir={urllib.parse.quote(relative_dir)}")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _render_index(self, params: dict[str, list[str]]) -> str:
        date = params.get("date", [""])[0]
        plate = params.get("plate", [""])[0]
        status = params.get("status", [""])[0]
        behavior = params.get("behavior", [""])[0]
        records = self.store.list_events(
            date=date or None,
            plate=plate or None,
            status=status or None,
            behavior=behavior or None,
        )
        rows = []
        for record in records:
            metadata = record.metadata
            relative_dir = self.store.relative_event_dir(record.event_dir)
            behaviors = ", ".join(html.escape(item.get("label", item.get("tag", ""))) for item in metadata.get("behaviors", []))
            codes = ", ".join(html.escape(item.get("code", "")) for item in metadata.get("violation_codes", []))
            rows.append(
                "<tr>"
                f"<td><a href='/event?dir={urllib.parse.quote(relative_dir)}'>{html.escape(metadata.get('event_id', relative_dir))}</a></td>"
                f"<td>{html.escape(metadata.get('occurred_at', ''))}</td>"
                f"<td>{html.escape(metadata.get('plate', ''))}</td>"
                f"<td>{html.escape(metadata.get('review_status', ''))}</td>"
                f"<td>{behaviors}</td>"
                f"<td>{codes}</td>"
                "</tr>"
            )

        return self._page(
            "事件复核",
            f"""
            <form method="get" class="filters">
              <input name="date" placeholder="日期 YYYY-MM-DD" value="{html.escape(date)}">
              <input name="plate" placeholder="车牌" value="{html.escape(plate)}">
              <input name="status" placeholder="状态 pending/confirmed/rejected" value="{html.escape(status)}">
              <input name="behavior" placeholder="行为标签" value="{html.escape(behavior)}">
              <button type="submit">筛选</button>
            </form>
            <table>
              <thead><tr><th>事件</th><th>时间</th><th>车牌</th><th>状态</th><th>行为</th><th>候选代码</th></tr></thead>
              <tbody>{''.join(rows) or '<tr><td colspan="6">暂无事件</td></tr>'}</tbody>
            </table>
            """,
        )

    def _render_event(self, relative_dir: str) -> str:
        record = self.store.get_event(relative_dir)
        metadata = record.metadata
        media_items = []
        for slot, filename in metadata.get("evidence_files", {}).items():
            url = f"/media?dir={urllib.parse.quote(relative_dir)}&file={urllib.parse.quote(filename)}"
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                media_items.append(f"<figure><img src='{url}'><figcaption>{html.escape(slot)}</figcaption></figure>")
            elif filename.lower().endswith((".mp4", ".webm", ".mov")):
                media_items.append(f"<figure><video src='{url}' controls></video><figcaption>{html.escape(slot)}</figcaption></figure>")

        codes = "".join(
            f"<li>{html.escape(item.get('code', ''))} - {html.escape(item.get('title', ''))}</li>"
            for item in metadata.get("violation_codes", [])
        )
        behaviors = "".join(
            f"<li>{html.escape(item.get('tag', ''))} - {html.escape(item.get('label', ''))} ({float(item.get('confidence', 0)):.2f})</li>"
            for item in metadata.get("behaviors", [])
        )

        return self._page(
            "事件详情",
            f"""
            <p><a href="/">返回列表</a></p>
            <h2>{html.escape(metadata.get('event_id', relative_dir))}</h2>
            <form method="post" action="/event/update">
              <input type="hidden" name="dir" value="{html.escape(relative_dir)}">
              <label>车牌 <input name="plate" value="{html.escape(metadata.get('plate', ''))}"></label>
              <label>复核状态
                <select name="review_status">
                  {self._status_options(metadata.get('review_status', 'pending'))}
                </select>
              </label>
              <label>备注 <textarea name="notes">{html.escape(metadata.get('notes', ''))}</textarea></label>
              <label>候选行为 JSON <textarea name="behaviors_json">{html.escape(json.dumps(metadata.get('behaviors', []), ensure_ascii=False, indent=2))}</textarea></label>
              <label>候选违法代码 JSON <textarea name="violation_codes_json">{html.escape(json.dumps(metadata.get('violation_codes', []), ensure_ascii=False, indent=2))}</textarea></label>
              <button type="submit">保存复核</button>
            </form>
            <section><h3>候选行为</h3><ul>{behaviors}</ul></section>
            <section><h3>候选违法代码</h3><ul>{codes}</ul></section>
            <section class="media">{''.join(media_items) or '<p>该事件没有媒体文件。</p>'}</section>
            <details><summary>原始元数据</summary><pre>{html.escape(json.dumps(metadata, ensure_ascii=False, indent=2))}</pre></details>
            """,
        )

    def _status_options(self, selected: str) -> str:
        statuses = ["pending", "confirmed", "rejected", "needs_more_evidence"]
        return "".join(
            f"<option value='{status}'{' selected' if status == selected else ''}>{status}</option>"
            for status in statuses
        )

    def _send_media(self, params: dict[str, list[str]]) -> None:
        relative_dir = params.get("dir", [""])[0]
        filename = params.get("file", [""])[0]
        record = self.store.get_event(relative_dir)
        media_path = (record.event_dir / filename).resolve()
        if not str(media_path).startswith(str(record.event_dir.resolve())) or not media_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "未找到媒体文件")
            return

        content_type = "application/octet-stream"
        if media_path.suffix.lower() in {".jpg", ".jpeg"}:
            content_type = "image/jpeg"
        elif media_path.suffix.lower() == ".png":
            content_type = "image/png"
        elif media_path.suffix.lower() == ".mp4":
            content_type = "video/mp4"

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(media_path.stat().st_size))
        self.end_headers()
        with media_path.open("rb") as file:
            self.wfile.write(file.read())

    def _send_html(self, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _page(self, title: str, content: str) -> str:
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #17202a; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #d7dde5; padding: 8px; text-align: left; vertical-align: top; }}
    input, select, textarea, button {{ font: inherit; margin: 4px 8px 8px 0; padding: 6px 8px; }}
    textarea {{ display: block; width: min(900px, 100%); min-height: 90px; }}
    img, video {{ max-width: min(900px, 100%); border: 1px solid #d7dde5; }}
    figure {{ margin: 16px 0; }}
    pre {{ overflow: auto; background: #f5f7fa; padding: 12px; }}
    .filters {{ margin-bottom: 16px; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  {content}
</body>
</html>"""


def run_review_server(root: str | Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    store = EventStore(root)

    class BoundReviewHandler(ReviewHandler):
        pass

    BoundReviewHandler.store = store
    server = ThreadingHTTPServer((host, port), BoundReviewHandler)
    print(f"复核服务已启动：http://{host}:{port}/")
    print("按 Ctrl+C 停止。")
    server.serve_forever()
