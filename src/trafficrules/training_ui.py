from __future__ import annotations

import base64
import html
import json
import mimetypes
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from .dataset_tools import (
    YoloDatasetResult,
    create_synthetic_plate_dataset,
    create_synthetic_road_dataset,
    import_ccpd_plate_dataset,
)
from .export import export_yolo_model
from .training import train_yolo_detector
from .vlm_annotation import OpenAICompatibleVlmAnnotator, load_vlm_config


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class TrainingJob:
    id: str
    kind: str
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, str] = field(default_factory=dict)
    error: str = ""
    logs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "logs": self.logs[-100:],
        }


class TrainingWorkspace:
    def __init__(
        self,
        root: str | Path = ".",
        datasets_dir: str | Path = "datasets",
        runs_dir: str | Path = "runs",
        ui_config: str | Path = "configs/training_ui.json",
    ) -> None:
        self.root = Path(root).resolve()
        self.datasets_dir = self._resolve_inside_root(datasets_dir)
        self.runs_dir = self._resolve_inside_root(runs_dir)
        self.ui_config = self._resolve_inside_root(ui_config)
        self.vlm_config = load_vlm_config(self.ui_config)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, TrainingJob] = {}
        self._lock = threading.Lock()

    def list_datasets(self) -> list[dict[str, Any]]:
        datasets: list[dict[str, Any]] = []
        for path in sorted(self.datasets_dir.iterdir() if self.datasets_dir.exists() else []):
            if not path.is_dir():
                continue
            yaml_files = sorted(path.glob("*.yaml")) + sorted(path.glob("*.yml"))
            datasets.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "yaml": str(yaml_files[0]) if yaml_files else "",
                    "classes": self.read_classes(path.name),
                    "train_images": len(self.list_images(path.name, "train")),
                    "val_images": len(self.list_images(path.name, "val")),
                }
            )
        return datasets

    def create_empty_dataset(self, name: str, classes: list[str]) -> dict[str, Any]:
        dataset_dir = self._dataset_dir(name)
        for split in ["train", "val"]:
            (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        yaml_path = dataset_dir / f"{dataset_dir.name}.yaml"
        yaml_path.write_text(_yolo_yaml_text(dataset_dir, classes), encoding="utf-8")
        return {"name": dataset_dir.name, "yaml": str(yaml_path)}

    def create_synthetic_dataset(self, kind: str, name: str, train_count: int, val_count: int) -> dict[str, Any]:
        output = self._dataset_dir(name)
        if kind == "plate":
            result = create_synthetic_plate_dataset(output, train_count=train_count, val_count=val_count)
        elif kind == "road":
            result = create_synthetic_road_dataset(output, train_count=train_count, val_count=val_count)
        else:
            raise ValueError(f"未知合成数据类型：{kind}")
        return _dataset_result_to_dict(result)

    def import_ccpd(self, source: str, name: str, max_images: int | None, val_ratio: float) -> dict[str, Any]:
        result = import_ccpd_plate_dataset(
            source_dir=source,
            output_dir=self._dataset_dir(name),
            max_images=max_images,
            val_ratio=val_ratio,
        )
        return _dataset_result_to_dict(result)

    def upload_images(self, dataset: str, split: str, files: list[dict[str, str]]) -> dict[str, Any]:
        image_dir = self._dataset_dir(dataset) / "images" / _normalize_split(split)
        image_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for item in files:
            filename = _safe_filename(item.get("name", "image.jpg"))
            suffix = Path(filename).suffix.lower()
            if suffix not in IMAGE_SUFFIXES:
                raise ValueError(f"不支持的图片类型：{filename}")
            data_url = item.get("data", "")
            content = _decode_data_url(data_url)
            target = _unique_path(image_dir / filename)
            target.write_bytes(content)
            saved.append(target.name)
        return {"saved": saved}

    def import_images_from_dir(
        self,
        source: str | Path,
        dataset: str,
        split: str,
        recursive: bool = True,
        limit: int | None = None,
    ) -> dict[str, Any]:
        source_dir = Path(source).expanduser().resolve()
        if not source_dir.is_dir():
            raise FileNotFoundError(f"图片目录不存在：{source_dir}")
        image_dir = self._dataset_dir(dataset) / "images" / _normalize_split(split)
        image_dir.mkdir(parents=True, exist_ok=True)

        iterator = source_dir.rglob("*") if recursive else source_dir.iterdir()
        images = [path for path in iterator if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
        images.sort()
        if limit is not None:
            images = images[:limit]

        saved: list[str] = []
        for source_image in images:
            target = _unique_path(image_dir / _safe_filename(source_image.name))
            target.write_bytes(source_image.read_bytes())
            saved.append(target.name)
        return {"saved": saved, "source": str(source_dir)}

    def list_images(self, dataset: str, split: str) -> list[str]:
        image_dir = self._dataset_dir(dataset) / "images" / _normalize_split(split)
        if not image_dir.exists():
            return []
        return sorted(path.name for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)

    def image_path(self, dataset: str, split: str, filename: str) -> Path:
        image_dir = self._dataset_dir(dataset) / "images" / _normalize_split(split)
        return self._resolve_inside(image_dir, filename)

    def label_path(self, dataset: str, split: str, filename: str) -> Path:
        label_dir = self._dataset_dir(dataset) / "labels" / _normalize_split(split)
        label_dir.mkdir(parents=True, exist_ok=True)
        return label_dir / f"{Path(filename).stem}.txt"

    def read_labels(self, dataset: str, split: str, filename: str) -> list[dict[str, float | int]]:
        path = self.label_path(dataset, split, filename)
        if not path.exists():
            return []
        labels: list[dict[str, float | int]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            labels.append(
                {
                    "class_id": int(parts[0]),
                    "cx": float(parts[1]),
                    "cy": float(parts[2]),
                    "w": float(parts[3]),
                    "h": float(parts[4]),
                }
            )
        return labels

    def save_labels(self, dataset: str, split: str, filename: str, labels: list[dict[str, Any]]) -> dict[str, Any]:
        path = self.label_path(dataset, split, filename)
        lines = []
        for label in labels:
            class_id = int(label.get("class_id", 0))
            cx = _clamp(float(label.get("cx", 0)))
            cy = _clamp(float(label.get("cy", 0)))
            width = _clamp(float(label.get("w", 0)))
            height = _clamp(float(label.get("h", 0)))
            if width <= 0 or height <= 0:
                continue
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}\n")
        path.write_text("".join(lines), encoding="utf-8")
        return {"label_path": str(path), "labels": len(lines)}

    def read_classes(self, dataset: str) -> list[str]:
        dataset_dir = self._dataset_dir(dataset)
        yaml_files = sorted(dataset_dir.glob("*.yaml")) + sorted(dataset_dir.glob("*.yml"))
        if not yaml_files:
            return ["license_plate"]
        return _parse_yolo_classes(yaml_files[0])

    def dataset_yaml(self, dataset: str) -> Path:
        dataset_dir = self._dataset_dir(dataset)
        yaml_files = sorted(dataset_dir.glob("*.yaml")) + sorted(dataset_dir.glob("*.yml"))
        if not yaml_files:
            raise FileNotFoundError(f"数据集没有 yaml：{dataset}")
        return yaml_files[0]

    def start_train_job(
        self,
        dataset: str,
        model: str,
        epochs: int,
        imgsz: int,
        batch: int,
        device: str,
        name: str,
    ) -> TrainingJob:
        data_yaml = self.dataset_yaml(dataset)
        project = self.runs_dir / "train"

        def work(job: TrainingJob) -> None:
            job.logs.append(f"数据集：{data_yaml}")
            job.logs.append(f"初始模型：{model}")
            result = train_yolo_detector(
                data_yaml=data_yaml,
                model_path=model,
                epochs=epochs,
                image_size=imgsz,
                batch=batch,
                device=device,
                project=project,
                name=name,
            )
            job.result = {
                "run_dir": str(result.run_dir),
                "best_model": str(result.best_model),
                "last_model": str(result.last_model),
            }
            job.logs.append(f"best 模型：{result.best_model}")

        return self._start_job("train", work)

    def start_export_job(
        self,
        model: str,
        export_format: str,
        imgsz: int,
        device: str | None,
        name: str | None,
    ) -> TrainingJob:
        def work(job: TrainingJob) -> None:
            job.logs.append(f"输入模型：{model}")
            result = export_yolo_model(
                model_path=model,
                export_format=export_format,
                image_size=imgsz,
                device=device,
                name=name or None,
            )
            job.result = {"output": str(result.output)}
            job.logs.append(f"导出模型：{result.output}")

        return self._start_job("export", work)

    def auto_annotate_image(self, dataset: str, split: str, filename: str, overwrite: bool = True) -> dict[str, Any]:
        label_path = self.label_path(dataset, split, filename)
        if label_path.exists() and label_path.read_text(encoding="utf-8").strip() and not overwrite:
            return {"labels": self.read_labels(dataset, split, filename), "skipped": True}

        image_path = self.image_path(dataset, split, filename)
        annotator = OpenAICompatibleVlmAnnotator(self.vlm_config)
        labels = annotator.annotate_image(image_path, self.read_classes(dataset))
        self.save_labels(dataset, split, filename, labels)
        return {"labels": labels, "skipped": False}

    def start_auto_label_job(
        self,
        dataset: str,
        split: str,
        overwrite: bool = False,
        limit: int | None = None,
    ) -> TrainingJob:
        files = self.list_images(dataset, split)
        if limit is not None:
            files = files[:limit]

        def work(job: TrainingJob) -> None:
            saved = 0
            skipped = 0
            failed = 0
            job.logs.append(f"VLM 模型：{self.vlm_config.model}")
            job.logs.append(f"接口：{self.vlm_config.base_url}")
            for filename in files:
                try:
                    result = self.auto_annotate_image(dataset, split, filename, overwrite=overwrite)
                except Exception as exc:
                    failed += 1
                    job.logs.append(f"{filename}: 失败，{exc}")
                    continue
                if result.get("skipped"):
                    skipped += 1
                    job.logs.append(f"{filename}: 跳过已有标注")
                else:
                    saved += 1
                    job.logs.append(f"{filename}: 保存 {len(result.get('labels', []))} 个框")
            job.result = {"saved": str(saved), "skipped": str(skipped), "failed": str(failed)}

        return self._start_job("auto_label", work)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [job.to_dict() for job in sorted(self.jobs.values(), key=lambda item: item.created_at, reverse=True)]

    def _start_job(self, kind: str, work: Callable[[TrainingJob], None]) -> TrainingJob:
        job = TrainingJob(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self.jobs[job.id] = job

        def runner() -> None:
            job.status = "running"
            job.started_at = time.time()
            try:
                work(job)
            except Exception as exc:
                job.status = "failed"
                job.error = str(exc)
                job.logs.append(str(exc))
            else:
                job.status = "succeeded"
            finally:
                job.finished_at = time.time()

        threading.Thread(target=runner, name=f"trafficrules-{kind}-{job.id}", daemon=True).start()
        return job

    def _dataset_dir(self, name: str) -> Path:
        return self._resolve_inside(self.datasets_dir, _safe_dataset_name(name))

    def _resolve_inside_root(self, path: str | Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        candidate = candidate.resolve()
        if not _is_relative_to(candidate, self.root):
            raise PermissionError("路径越界")
        return candidate

    def _resolve_inside(self, base: Path, relative: str | Path) -> Path:
        candidate = (base / relative).resolve()
        if not _is_relative_to(candidate, base.resolve()):
            raise PermissionError("路径越界")
        return candidate


class TrainingUIHandler(BaseHTTPRequestHandler):
    workspace: TrainingWorkspace

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                self._send_html(_render_app())
            elif parsed.path == "/api/state":
                self._send_json({"datasets": self.workspace.list_datasets(), "jobs": self.workspace.list_jobs()})
            elif parsed.path == "/api/images":
                dataset = params.get("dataset", [""])[0]
                split = params.get("split", ["train"])[0]
                self._send_json({"images": self.workspace.list_images(dataset, split)})
            elif parsed.path == "/api/labels":
                dataset = params.get("dataset", [""])[0]
                split = params.get("split", ["train"])[0]
                filename = params.get("file", [""])[0]
                self._send_json(
                    {
                        "labels": self.workspace.read_labels(dataset, split, filename),
                        "classes": self.workspace.read_classes(dataset),
                    }
                )
            elif parsed.path == "/image":
                self._send_image(params)
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "未找到页面")
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            data = self._read_json()
            if parsed.path == "/api/dataset/create":
                result = self.workspace.create_empty_dataset(
                    name=str(data.get("name", "plate_manual")),
                    classes=_classes_from_text(str(data.get("classes", "license_plate"))),
                )
                self._send_json(result)
            elif parsed.path == "/api/dataset/synthetic":
                result = self.workspace.create_synthetic_dataset(
                    kind=str(data.get("kind", "plate")),
                    name=str(data.get("name", "plate_synthetic")),
                    train_count=int(data.get("train_count", 80)),
                    val_count=int(data.get("val_count", 20)),
                )
                self._send_json(result)
            elif parsed.path == "/api/dataset/import-ccpd":
                max_images_value = data.get("max_images")
                max_images = int(max_images_value) if max_images_value else None
                result = self.workspace.import_ccpd(
                    source=str(data.get("source", "")),
                    name=str(data.get("name", "plate_ccpd")),
                    max_images=max_images,
                    val_ratio=float(data.get("val_ratio", 0.2)),
                )
                self._send_json(result)
            elif parsed.path == "/api/upload-images":
                result = self.workspace.upload_images(
                    dataset=str(data.get("dataset", "")),
                    split=str(data.get("split", "train")),
                    files=list(data.get("files", [])),
                )
                self._send_json(result)
            elif parsed.path == "/api/import-images-dir":
                limit_value = data.get("limit")
                limit = int(limit_value) if limit_value else None
                result = self.workspace.import_images_from_dir(
                    source=str(data.get("source", "")),
                    dataset=str(data.get("dataset", "")),
                    split=str(data.get("split", "train")),
                    recursive=bool(data.get("recursive", True)),
                    limit=limit,
                )
                self._send_json(result)
            elif parsed.path == "/api/labels/save":
                result = self.workspace.save_labels(
                    dataset=str(data.get("dataset", "")),
                    split=str(data.get("split", "train")),
                    filename=str(data.get("file", "")),
                    labels=list(data.get("labels", [])),
                )
                self._send_json(result)
            elif parsed.path == "/api/auto-label/image":
                result = self.workspace.auto_annotate_image(
                    dataset=str(data.get("dataset", "")),
                    split=str(data.get("split", "train")),
                    filename=str(data.get("file", "")),
                    overwrite=bool(data.get("overwrite", True)),
                )
                self._send_json(result)
            elif parsed.path == "/api/auto-label/batch":
                limit_value = data.get("limit")
                limit = int(limit_value) if limit_value else None
                job = self.workspace.start_auto_label_job(
                    dataset=str(data.get("dataset", "")),
                    split=str(data.get("split", "train")),
                    overwrite=bool(data.get("overwrite", False)),
                    limit=limit,
                )
                self._send_json(job.to_dict())
            elif parsed.path == "/api/train":
                job = self.workspace.start_train_job(
                    dataset=str(data.get("dataset", "")),
                    model=str(data.get("model", "yolo11n.pt")),
                    epochs=int(data.get("epochs", 1)),
                    imgsz=int(data.get("imgsz", 320)),
                    batch=int(data.get("batch", 1)),
                    device=str(data.get("device", "cpu")),
                    name=str(data.get("name", "web_train")),
                )
                self._send_json(job.to_dict())
            elif parsed.path == "/api/export":
                job = self.workspace.start_export_job(
                    model=str(data.get("model", "")),
                    export_format=str(data.get("format", "onnx")),
                    imgsz=int(data.get("imgsz", 640)),
                    device=str(data.get("device", "") or "") or None,
                    name=str(data.get("name", "") or "") or None,
                )
                self._send_json(job.to_dict())
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "未找到接口")
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_image(self, params: dict[str, list[str]]) -> None:
        dataset = params.get("dataset", [""])[0]
        split = params.get("split", ["train"])[0]
        filename = params.get("file", [""])[0]
        path = self.workspace.image_path(dataset, split, filename)
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "未找到图片")
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        with path.open("rb") as file:
            self.wfile.write(file.read())

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        return json.loads(body or "{}")

    def _send_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_html(self, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def run_training_ui(
    root: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8770,
    datasets_dir: str | Path = "datasets",
    runs_dir: str | Path = "runs",
    ui_config: str | Path = "configs/training_ui.json",
) -> None:
    workspace = TrainingWorkspace(root=root, datasets_dir=datasets_dir, runs_dir=runs_dir, ui_config=ui_config)

    class BoundTrainingUIHandler(TrainingUIHandler):
        pass

    BoundTrainingUIHandler.workspace = workspace
    server = ThreadingHTTPServer((host, port), BoundTrainingUIHandler)
    print(f"训练工作台已启动：http://{host}:{port}/")
    print("按 Ctrl+C 停止。")
    server.serve_forever()


def _render_app() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>trafficrules 训练工作台</title>
  <style>
    :root {
      --bg: #f6f7f9;
      --panel: #ffffff;
      --line: #d9dee7;
      --text: #18212f;
      --muted: #667085;
      --accent: #1769aa;
      --ok: #16794c;
      --bad: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background: var(--bg);
    }
    header {
      height: 56px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 20px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    h1 { margin: 0; font-size: 18px; font-weight: 650; }
    main {
      display: grid;
      grid-template-columns: minmax(280px, 360px) minmax(480px, 1fr);
      gap: 16px;
      padding: 16px;
    }
    .guide {
      grid-column: 1 / -1;
      display: grid;
      grid-template-columns: repeat(5, minmax(120px, 1fr));
      gap: 10px;
      padding: 12px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }
    .guide-step {
      display: grid;
      grid-template-columns: 28px 1fr;
      gap: 8px;
      align-items: start;
      color: var(--muted);
      font-size: 12px;
    }
    .badge {
      width: 26px;
      height: 26px;
      border-radius: 999px;
      display: inline-grid;
      place-items: center;
      background: var(--accent);
      color: #fff;
      font-size: 13px;
      font-weight: 700;
    }
    .guide-step strong { display: block; color: var(--text); font-size: 13px; margin-bottom: 2px; }
    section, aside {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
    }
    h2 { margin: 0 0 6px; font-size: 15px; }
    .hint { margin: 0 0 10px; color: var(--muted); font-size: 12px; line-height: 1.45; }
    .step-title {
      display: flex;
      gap: 8px;
      align-items: center;
    }
    label { display: block; font-size: 12px; color: var(--muted); margin-top: 10px; }
    input, select, button, textarea {
      width: 100%;
      min-height: 34px;
      margin-top: 5px;
      padding: 7px 9px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      font: inherit;
    }
    button {
      width: auto;
      min-width: 92px;
      border-color: var(--accent);
      background: var(--accent);
      color: #fff;
      cursor: pointer;
    }
    button.secondary {
      border-color: var(--line);
      background: #fff;
      color: var(--text);
    }
    .row {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .stack { display: grid; gap: 12px; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: end; }
    .muted { color: var(--muted); font-size: 12px; }
    .status-ok { color: var(--ok); }
    .status-bad { color: var(--bad); }
    .datasets, .images, .jobs {
      display: grid;
      gap: 6px;
      max-height: 220px;
      overflow: auto;
    }
    .item {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
      background: #fbfcfe;
      cursor: pointer;
    }
    .item.active { border-color: var(--accent); background: #eef6fc; }
    .workarea {
      display: grid;
      grid-template-columns: minmax(360px, 1fr) 280px;
      gap: 12px;
    }
    .canvas-wrap {
      position: relative;
      min-height: 360px;
      display: grid;
      place-items: center;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #101820;
      overflow: hidden;
    }
    canvas {
      max-width: 100%;
      max-height: 68vh;
      background: #0f1720;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 6px;
      text-align: left;
    }
    pre {
      margin: 0;
      max-height: 240px;
      overflow: auto;
      padding: 10px;
      border-radius: 6px;
      background: #111827;
      color: #d1d5db;
      font-size: 12px;
    }
    @media (max-width: 960px) {
      main, .workarea, .guide { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>trafficrules 训练工作台</h1>
    <span class="muted" id="summary">加载中</span>
  </header>
  <main>
    <div class="guide">
      <div class="guide-step"><span class="badge">1</span><div><strong>建数据集</strong>先建空集，或用合成数据试跑。</div></div>
      <div class="guide-step"><span class="badge">2</span><div><strong>放图片</strong>少量上传，大量用目录导入。</div></div>
      <div class="guide-step"><span class="badge">3</span><div><strong>标注</strong>画框或 AI 预标，再人工复核。</div></div>
      <div class="guide-step"><span class="badge">4</span><div><strong>训练</strong>先小轮次 smoke，确认能跑。</div></div>
      <div class="guide-step"><span class="badge">5</span><div><strong>导出</strong>导出 ONNX，再转 RKNN 上板。</div></div>
    </div>
    <aside class="stack">
      <section>
        <h2 class="step-title"><span class="badge">1</span>选择数据集</h2>
        <p class="hint">先选一个已有数据集；如果没有，就在下面新建。</p>
        <div class="datasets" id="datasets"></div>
      </section>
      <section>
        <h2 class="step-title"><span class="badge">1</span>新建数据集</h2>
        <p class="hint">车牌检测通常只填 `license_plate`；道路语义可以填多个类别，用逗号分隔。</p>
        <div class="row">
          <label>数据集名称<input id="newName" value="plate_manual"></label>
          <label>类别列表<input id="newClasses" value="license_plate"></label>
        </div>
        <div class="toolbar">
          <button onclick="createDataset()">创建空数据集</button>
          <button class="secondary" onclick="createSynthetic('plate')">生成车牌试跑数据</button>
          <button class="secondary" onclick="createSynthetic('road')">生成道路试跑数据</button>
        </div>
      </section>
      <section>
        <h2 class="step-title"><span class="badge">1</span>导入 CCPD</h2>
        <p class="hint">如果你已经下载 CCPD，填图片目录即可自动转成 YOLO 车牌框和 OCR 清单。</p>
        <label>CCPD 图片目录<input id="ccpdSource" placeholder="D:\\datasets\\CCPD2019\\ccpd_base"></label>
        <div class="row">
          <label>导入后的数据集名<input id="ccpdName" value="plate_ccpd"></label>
          <label>最多图片<input id="ccpdMax" value="500" type="number"></label>
        </div>
        <button onclick="importCcpd()">开始导入 CCPD</button>
      </section>
      <section>
        <h2 class="step-title"><span class="badge">2</span>放入训练图片</h2>
        <p class="hint">少量图片用“上传”；抽帧后的大量图片用“导入目录”。先放 train，再放 val。</p>
        <div class="row">
          <label>图片放到哪个划分
            <select id="split" onchange="loadImages()">
              <option value="train">train</option>
              <option value="val">val</option>
            </select>
          </label>
          <label>选择多张图片上传<input id="uploadInput" type="file" accept="image/*" multiple></label>
        </div>
        <button onclick="uploadImages()">上传所选图片</button>
        <label>从本机目录导入<input id="importImageDir" placeholder="D:\\dashcam\\frames"></label>
        <div class="row">
          <label>导入上限<input id="importImageLimit" type="number" value="500"></label>
          <label>递归
            <select id="importRecursive">
              <option value="true">是</option>
              <option value="false">否</option>
            </select>
          </label>
        </div>
        <button class="secondary" onclick="importImagesDir()">从目录批量导入</button>
        <div class="images" id="images"></div>
      </section>
    </aside>
    <section class="stack">
      <h2 class="step-title"><span class="badge">3</span>标注与复核</h2>
      <p class="hint">在图片上拖拽画框；AI 预标只是草稿，保存前请人工检查框的位置和类别。</p>
      <div class="workarea">
        <div class="canvas-wrap">
          <canvas id="canvas" width="960" height="540"></canvas>
        </div>
        <div class="stack">
          <label>当前要画的类别<select id="classSelect"></select></label>
          <div class="toolbar">
            <button onclick="saveLabels()">保存当前图片标注</button>
            <button class="secondary" onclick="saveAndNext()">保存并进入下一张</button>
            <button class="secondary" onclick="autoLabelCurrent()">AI 预标这张图</button>
            <button class="secondary" onclick="undoBox()">撤销框</button>
          </div>
          <div class="row">
            <label>AI 批量张数上限<input id="autoLimit" type="number" value="20"></label>
            <label>是否覆盖已有标注
              <select id="autoOverwrite">
                <option value="false">否</option>
                <option value="true">是</option>
              </select>
            </label>
          </div>
          <button class="secondary" onclick="autoLabelBatch()">AI 批量预标当前 train/val</button>
          <div class="toolbar">
            <button class="secondary" onclick="prevImage()">上一张</button>
            <button class="secondary" onclick="nextImage()">下一张</button>
          </div>
          <table>
            <thead><tr><th>类</th><th>cx</th><th>cy</th><th>w</th><th>h</th></tr></thead>
            <tbody id="labelRows"></tbody>
          </table>
        </div>
      </div>
      <section>
        <h2 class="step-title"><span class="badge">4</span>训练模型</h2>
        <p class="hint">第一次建议 epochs=1 到 5、imgsz=320，确认能跑通后再增加轮数和图片尺寸。</p>
        <div class="row">
          <label>初始模型路径<input id="trainModel" value="yolo11n.pt"></label>
          <label>训练任务名<input id="trainName" value="web_plate_train"></label>
          <label>训练轮数 epochs<input id="epochs" type="number" value="1"></label>
          <label>图片尺寸 imgsz<input id="imgsz" type="number" value="320"></label>
          <label>批大小 batch<input id="batch" type="number" value="1"></label>
          <label>设备 device，CPU 填 cpu，显卡填 0<input id="device" value="cpu"></label>
        </div>
        <div class="toolbar">
          <button onclick="startTrain()">开始训练当前数据集</button>
          <button class="secondary" onclick="startExport()">导出 ONNX 给 RKNN 转换</button>
        </div>
        <label>要导出的 best.pt 路径<input id="exportModel" placeholder="runs/train/web_plate_train/weights/best.pt"></label>
      </section>
      <section>
        <h2 class="step-title"><span class="badge">5</span>任务日志和结果</h2>
        <p class="hint">训练、导出、AI 批量预标都会出现在这里；点任务可查看输出路径或错误信息。</p>
        <div class="jobs" id="jobs"></div>
        <pre id="log"></pre>
      </section>
    </section>
  </main>
  <script>
    let state = { datasets: [], jobs: [] };
    let currentDataset = "";
    let currentImage = "";
    let imageList = [];
    let labels = [];
    let classes = ["license_plate"];
    let image = new Image();
    let dragStart = null;
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");

    async function api(path, body) {
      const options = body === undefined ? {} : {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      };
      const res = await fetch(path, options);
      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || res.statusText);
      return data;
    }

    async function refresh() {
      state = await api("/api/state");
      renderDatasets();
      renderJobs();
      document.getElementById("summary").textContent = `${state.datasets.length} 个数据集，${state.jobs.length} 个任务`;
    }

    function renderDatasets() {
      const box = document.getElementById("datasets");
      box.innerHTML = "";
      state.datasets.forEach(ds => {
        const item = document.createElement("div");
        item.className = "item" + (ds.name === currentDataset ? " active" : "");
        item.innerHTML = `<strong>${escapeHtml(ds.name)}</strong><div class="muted">train ${ds.train_images} / val ${ds.val_images}</div>`;
        item.onclick = () => selectDataset(ds.name);
        box.appendChild(item);
      });
      if (!currentDataset && state.datasets[0]) selectDataset(state.datasets[0].name);
    }

    async function selectDataset(name) {
      currentDataset = name;
      currentImage = "";
      await loadImages();
      renderDatasets();
    }

    async function loadImages() {
      if (!currentDataset) return;
      const split = document.getElementById("split").value;
      const data = await api(`/api/images?dataset=${encodeURIComponent(currentDataset)}&split=${split}`);
      imageList = data.images || [];
      const box = document.getElementById("images");
      box.innerHTML = "";
      imageList.forEach(name => {
        const item = document.createElement("div");
        item.className = "item" + (name === currentImage ? " active" : "");
        item.textContent = name;
        item.onclick = () => selectImage(name);
        box.appendChild(item);
      });
      if (!currentImage && imageList[0]) await selectImage(imageList[0]);
    }

    async function selectImage(name) {
      currentImage = name;
      const split = document.getElementById("split").value;
      const data = await api(`/api/labels?dataset=${encodeURIComponent(currentDataset)}&split=${split}&file=${encodeURIComponent(name)}`);
      labels = data.labels || [];
      classes = data.classes || ["license_plate"];
      const classSelect = document.getElementById("classSelect");
      classSelect.innerHTML = "";
      classes.forEach((name, index) => {
        const option = document.createElement("option");
        option.value = index;
        option.textContent = name;
        classSelect.appendChild(option);
      });
      image = new Image();
      image.onload = draw;
      image.src = `/image?dataset=${encodeURIComponent(currentDataset)}&split=${split}&file=${encodeURIComponent(currentImage)}&t=${Date.now()}`;
      await loadImages();
    }

    function draw(tempBox) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!image.naturalWidth) return;
      const scale = Math.min(canvas.width / image.naturalWidth, canvas.height / image.naturalHeight);
      const w = image.naturalWidth * scale;
      const h = image.naturalHeight * scale;
      const ox = (canvas.width - w) / 2;
      const oy = (canvas.height - h) / 2;
      ctx.drawImage(image, ox, oy, w, h);
      [...labels, ...(tempBox ? [tempBox] : [])].forEach((label, index) => {
        const box = labelToCanvas(label, ox, oy, w, h);
        ctx.strokeStyle = index === labels.length ? "#ffd166" : "#30d158";
        ctx.lineWidth = 2;
        ctx.strokeRect(box.x, box.y, box.w, box.h);
        ctx.fillStyle = "rgba(0,0,0,.72)";
        ctx.fillRect(box.x, Math.max(0, box.y - 22), 130, 22);
        ctx.fillStyle = "#fff";
        ctx.font = "13px system-ui";
        ctx.fillText(classes[label.class_id || 0] || "class", box.x + 5, Math.max(14, box.y - 7));
      });
      renderLabelRows();
    }

    function labelToCanvas(label, ox, oy, w, h) {
      return {
        x: ox + (label.cx - label.w / 2) * w,
        y: oy + (label.cy - label.h / 2) * h,
        w: label.w * w,
        h: label.h * h
      };
    }

    function pointToLabel(start, end) {
      const scale = Math.min(canvas.width / image.naturalWidth, canvas.height / image.naturalHeight);
      const w = image.naturalWidth * scale;
      const h = image.naturalHeight * scale;
      const ox = (canvas.width - w) / 2;
      const oy = (canvas.height - h) / 2;
      const x1 = clamp((Math.min(start.x, end.x) - ox) / w);
      const y1 = clamp((Math.min(start.y, end.y) - oy) / h);
      const x2 = clamp((Math.max(start.x, end.x) - ox) / w);
      const y2 = clamp((Math.max(start.y, end.y) - oy) / h);
      return {
        class_id: Number(document.getElementById("classSelect").value || 0),
        cx: (x1 + x2) / 2,
        cy: (y1 + y2) / 2,
        w: x2 - x1,
        h: y2 - y1
      };
    }

    canvas.addEventListener("mousedown", event => {
      if (!currentImage) return;
      const rect = canvas.getBoundingClientRect();
      dragStart = { x: event.clientX - rect.left, y: event.clientY - rect.top };
    });
    canvas.addEventListener("mousemove", event => {
      if (!dragStart) return;
      const rect = canvas.getBoundingClientRect();
      const end = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      draw(pointToLabel(dragStart, end));
    });
    canvas.addEventListener("mouseup", event => {
      if (!dragStart) return;
      const rect = canvas.getBoundingClientRect();
      const end = { x: event.clientX - rect.left, y: event.clientY - rect.top };
      const label = pointToLabel(dragStart, end);
      dragStart = null;
      if (label.w > 0.003 && label.h > 0.003) labels.push(label);
      draw();
    });

    async function createDataset() {
      await api("/api/dataset/create", {
        name: document.getElementById("newName").value,
        classes: document.getElementById("newClasses").value
      });
      await refresh();
    }

    async function createSynthetic(kind) {
      await api("/api/dataset/synthetic", {
        kind,
        name: kind === "plate" ? "plate_synthetic" : "road_synthetic",
        train_count: 80,
        val_count: 20
      });
      await refresh();
    }

    async function importCcpd() {
      await api("/api/dataset/import-ccpd", {
        source: document.getElementById("ccpdSource").value,
        name: document.getElementById("ccpdName").value,
        max_images: document.getElementById("ccpdMax").value,
        val_ratio: 0.2
      });
      await refresh();
    }

    async function uploadImages() {
      if (!currentDataset) return;
      const input = document.getElementById("uploadInput");
      const files = await Promise.all([...input.files].map(file => new Promise(resolve => {
        const reader = new FileReader();
        reader.onload = () => resolve({ name: file.name, data: reader.result });
        reader.readAsDataURL(file);
      })));
      await api("/api/upload-images", {
        dataset: currentDataset,
        split: document.getElementById("split").value,
        files
      });
      input.value = "";
      await loadImages();
      await refresh();
    }

    async function importImagesDir() {
      if (!currentDataset) return;
      await api("/api/import-images-dir", {
        dataset: currentDataset,
        split: document.getElementById("split").value,
        source: document.getElementById("importImageDir").value,
        limit: Number(document.getElementById("importImageLimit").value || 0) || null,
        recursive: document.getElementById("importRecursive").value === "true"
      });
      await loadImages();
      await refresh();
    }

    async function saveLabels() {
      if (!currentDataset || !currentImage) return;
      await api("/api/labels/save", {
        dataset: currentDataset,
        split: document.getElementById("split").value,
        file: currentImage,
        labels
      });
    }

    async function saveAndNext() {
      await saveLabels();
      await nextImage();
    }

    function undoBox() {
      labels.pop();
      draw();
    }

    async function nextImage() {
      if (!imageList.length || !currentImage) return;
      const index = imageList.indexOf(currentImage);
      const next = imageList[Math.min(imageList.length - 1, index + 1)];
      if (next && next !== currentImage) await selectImage(next);
    }

    async function prevImage() {
      if (!imageList.length || !currentImage) return;
      const index = imageList.indexOf(currentImage);
      const previous = imageList[Math.max(0, index - 1)];
      if (previous && previous !== currentImage) await selectImage(previous);
    }

    async function autoLabelCurrent() {
      if (!currentDataset || !currentImage) return;
      const result = await api("/api/auto-label/image", {
        dataset: currentDataset,
        split: document.getElementById("split").value,
        file: currentImage,
        overwrite: true
      });
      labels = result.labels || [];
      draw();
      await refresh();
    }

    async function autoLabelBatch() {
      if (!currentDataset) return;
      await api("/api/auto-label/batch", {
        dataset: currentDataset,
        split: document.getElementById("split").value,
        overwrite: document.getElementById("autoOverwrite").value === "true",
        limit: Number(document.getElementById("autoLimit").value || 0) || null
      });
      await refresh();
    }

    async function startTrain() {
      if (!currentDataset) return;
      await api("/api/train", {
        dataset: currentDataset,
        model: document.getElementById("trainModel").value,
        epochs: Number(document.getElementById("epochs").value),
        imgsz: Number(document.getElementById("imgsz").value),
        batch: Number(document.getElementById("batch").value),
        device: document.getElementById("device").value,
        name: document.getElementById("trainName").value
      });
      await refresh();
    }

    async function startExport() {
      const model = document.getElementById("exportModel").value || `runs/train/${document.getElementById("trainName").value}/weights/best.pt`;
      await api("/api/export", {
        model,
        format: "onnx",
        imgsz: Number(document.getElementById("imgsz").value),
        device: document.getElementById("device").value
      });
      await refresh();
    }

    function renderLabelRows() {
      document.getElementById("labelRows").innerHTML = labels.map(label =>
        `<tr><td>${escapeHtml(classes[label.class_id] || label.class_id)}</td><td>${fmt(label.cx)}</td><td>${fmt(label.cy)}</td><td>${fmt(label.w)}</td><td>${fmt(label.h)}</td></tr>`
      ).join("");
    }

    function renderJobs() {
      const box = document.getElementById("jobs");
      box.innerHTML = "";
      state.jobs.forEach(job => {
        const item = document.createElement("div");
        const statusClass = job.status === "succeeded" ? "status-ok" : job.status === "failed" ? "status-bad" : "";
        item.className = "item";
        item.innerHTML = `<strong>${job.kind}</strong> <span class="${statusClass}">${job.status}</span><div class="muted">${job.id}</div>`;
        item.onclick = () => {
          document.getElementById("log").textContent = [...job.logs, job.error, JSON.stringify(job.result, null, 2)].filter(Boolean).join("\\n");
        };
        box.appendChild(item);
      });
    }

    function clamp(value) { return Math.max(0, Math.min(1, value)); }
    function fmt(value) { return Number(value).toFixed(3); }
    function escapeHtml(value) {
      return String(value).replace(/[&<>"']/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
    }

    refresh();
    setInterval(refresh, 2500);
  </script>
</body>
</html>"""


def _dataset_result_to_dict(result: YoloDatasetResult) -> dict[str, Any]:
    return {
        "dataset_dir": str(result.dataset_dir),
        "yaml": str(result.yaml_path),
        "train_images": result.train_images,
        "val_images": result.val_images,
    }


def _safe_dataset_name(name: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in name.strip())
    if not cleaned:
        raise ValueError("数据集名称不能为空")
    return cleaned


def _safe_filename(name: str) -> str:
    cleaned = Path(name).name.replace("\\", "_").replace("/", "_")
    if not cleaned:
        raise ValueError("文件名不能为空")
    return cleaned


def _normalize_split(split: str) -> str:
    if split not in {"train", "val"}:
        raise ValueError("split 只能是 train 或 val")
    return split


def _classes_from_text(value: str) -> list[str]:
    classes = [item.strip() for item in value.replace("\n", ",").split(",") if item.strip()]
    return classes or ["license_plate"]


def _decode_data_url(value: str) -> bytes:
    if "," not in value:
        raise ValueError("上传数据格式错误")
    header, encoded = value.split(",", 1)
    if ";base64" not in header:
        raise ValueError("只支持 base64 图片上传")
    return base64.b64decode(encoded)


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for index in range(1, 10_000):
        candidate = path.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"无法生成唯一文件名：{path}")


def _yolo_yaml_text(dataset_dir: Path, classes: list[str]) -> str:
    lines = [
        f"path: {dataset_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(classes)}",
    ]
    if len(classes) == 1:
        lines.append(f"names: ['{classes[0]}']")
    else:
        lines.append("names:")
        lines.extend(f"  {index}: {name}" for index, name in enumerate(classes))
    return "\n".join(lines) + "\n"


def _parse_yolo_classes(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("names:") and "[" in stripped and "]" in stripped:
            inside = stripped[stripped.index("[") + 1 : stripped.rindex("]")]
            return [item.strip().strip("'\"") for item in inside.split(",") if item.strip()]

    names: list[str] = []
    in_names = False
    for line in lines:
        if line.strip() == "names:":
            in_names = True
            continue
        if in_names:
            if not line.startswith(" "):
                break
            if ":" in line:
                names.append(line.split(":", 1)[1].strip().strip("'\""))
    return names or ["license_plate"]


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
    except ValueError:
        return False
    return True
