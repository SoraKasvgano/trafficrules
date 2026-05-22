from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DeploymentPackageResult:
    output: Path
    manifest_path: str
    model_count: int


SOURCE_FILES = [
    "pyproject.toml",
    "README.md",
    "LICENSE",
]
SOURCE_DIRS = [
    "src",
    "configs",
    "data",
    "deploy",
    "tools/rknn",
]
DOC_DIR = "docs"
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def create_deployment_package(
    root: str | Path = ".",
    output: str | Path = "runs/deploy/trafficrules_deploy.zip",
    target: str = "rk3588",
    package_name: str = "trafficrules_deploy",
    model_paths: dict[str, str | Path | None] | None = None,
    config_path: str | Path = "configs/default.json",
    catalog_path: str | Path = "data/violation_codes.json",
    include_docs: bool = True,
) -> DeploymentPackageResult:
    """生成包含程序、配置、模型和部署脚本的 zip 包。"""

    root_path = Path(root).resolve()
    output_path = _resolve_inside(root_path, output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = output_path.parent / f".{output_path.stem}_staging"
    if staging.exists():
        shutil.rmtree(staging)
    package_root = staging / _safe_package_name(package_name)
    app_root = package_root / "app"
    models_root = package_root / "models"
    scripts_root = package_root / "scripts"
    for directory in [app_root, models_root, scripts_root]:
        directory.mkdir(parents=True, exist_ok=True)

    merged_model_paths = {
        **_model_paths_from_config(root_path, config_path),
        **(model_paths or {}),
    }
    copied_models = _copy_models(root_path, models_root, merged_model_paths)
    _copy_app_files(root_path, app_root, include_docs=include_docs)
    deploy_config = _write_deploy_config(
        root_path=root_path,
        app_root=app_root,
        config_path=config_path,
        catalog_path=catalog_path,
        copied_models=copied_models,
    )
    manifest = _write_manifest(
        package_root=package_root,
        target=target,
        copied_models=copied_models,
        deploy_config=deploy_config,
    )
    _write_scripts(package_root, scripts_root, package_name=package_root.name)
    _write_deploy_readme(package_root, target=target)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(staging).as_posix())

    shutil.rmtree(staging)
    return DeploymentPackageResult(
        output=output_path,
        manifest_path=f"{package_root.name}/manifest.json",
        model_count=len(copied_models),
    )


def _copy_app_files(root: Path, app_root: Path, include_docs: bool) -> None:
    for relative in SOURCE_FILES:
        source = root / relative
        if source.exists():
            _copy_file(source, app_root / relative)
    for relative in SOURCE_DIRS:
        source = root / relative
        if source.exists():
            _copy_tree(source, app_root / relative)
    if include_docs:
        docs = root / DOC_DIR
        if docs.exists():
            _copy_tree(docs, app_root / DOC_DIR)


def _copy_models(root: Path, models_root: Path, model_paths: dict[str, str | Path | None]) -> dict[str, str]:
    copied: dict[str, str] = {}
    for role, raw_path in model_paths.items():
        if raw_path in {None, ""}:
            continue
        source = _resolve_inside(root, raw_path)
        if not source.is_file():
            raise FileNotFoundError(f"模型文件不存在：{source}")
        role_dir = models_root / _safe_path_part(role)
        role_dir.mkdir(parents=True, exist_ok=True)
        target = role_dir / source.name
        _copy_file(source, target)
        copied[role] = f"models/{role_dir.name}/{target.name}"
    return copied


def _model_paths_from_config(root: Path, config_path: str | Path) -> dict[str, str | Path]:
    source_config = _resolve_inside(root, config_path)
    if not source_config.exists():
        return {}
    raw = json.loads(source_config.read_text(encoding="utf-8"))
    model_paths: dict[str, str | Path] = {}
    models = raw.get("models", {})
    if not isinstance(models, dict):
        return model_paths
    for role, value in models.items():
        if isinstance(value, dict) and value.get("path"):
            model_paths[str(role)] = str(value["path"])
    return model_paths


def _write_deploy_config(
    root_path: Path,
    app_root: Path,
    config_path: str | Path,
    catalog_path: str | Path,
    copied_models: dict[str, str],
) -> str:
    source_config = _resolve_inside(root_path, config_path)
    if source_config.exists():
        config = json.loads(source_config.read_text(encoding="utf-8"))
    else:
        config = {}
    config.setdefault("storage", {})["events_dir"] = "events"
    config.setdefault("models", {})
    for role, package_path in copied_models.items():
        model_info = config["models"].setdefault(role, {})
        if not isinstance(model_info, dict):
            model_info = {}
            config["models"][role] = model_info
        model_info["path"] = package_path
        model_info["version"] = Path(package_path).name
    catalog = _resolve_inside(root_path, catalog_path)
    if catalog.exists():
        config["violation_catalog"] = "app/data/violation_codes.json"

    deploy_config = app_root / "configs" / "deploy.json"
    deploy_config.parent.mkdir(parents=True, exist_ok=True)
    deploy_config.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return "app/configs/deploy.json"


def _write_manifest(
    package_root: Path,
    target: str,
    copied_models: dict[str, str],
    deploy_config: str,
) -> dict:
    manifest = {
        "name": package_root.name,
        "type": "trafficrules_deployment_package",
        "target": target,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "entrypoints": {
            "one_click": "install_and_start.sh",
            "install": "scripts/install_linux.sh",
            "install_armbian_rk3588": "scripts/install_armbian_rk3588.sh",
            "auto_camera": "scripts/run_auto_camera.sh",
            "review_ui": "scripts/run_review.sh",
            "install_systemd": "scripts/install_systemd.sh",
            "rk3588_smoke": "scripts/run_rknn_smoke.sh",
        },
        "config": deploy_config,
        "models": copied_models,
        "notes": [
            "自动识别结果只作为疑似候选，必须人工复核。",
            "RK3588 上优先使用 .rknn 模型；ONNX/PT 模型可用于 PC 验证或继续转换。",
            "真实视频和车牌属于敏感数据，部署包不应包含未脱敏训练样本。",
        ],
    }
    (package_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def _write_scripts(package_root: Path, scripts_root: Path, package_name: str) -> None:
    one_click = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"
echo "trafficrules 一键部署开始。"
if command -v apt-get >/dev/null 2>&1; then
  bash scripts/install_armbian_rk3588.sh
else
  bash scripts/install_linux.sh
fi
SERVICE_NAME="${TRAFFICRULES_SERVICE_NAME:-trafficrules-auto.service}"
if [[ "$(id -u)" -eq 0 ]]; then
  bash scripts/install_systemd.sh
  systemctl restart "$SERVICE_NAME"
else
  sudo bash scripts/install_systemd.sh
  sudo systemctl restart "$SERVICE_NAME"
fi
bash scripts/check_runtime.sh || true
echo "一键部署完成。自动采集服务已启动。"
echo "查看日志：journalctl -u $SERVICE_NAME -f"
echo "复核 Web：bash scripts/run_review.sh，然后打开 http://设备IP:8765/"
"""
    install_armbian = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
if [[ "$(id -u)" -eq 0 ]]; then
  SUDO=""
else
  SUDO="sudo"
fi
if command -v apt-get >/dev/null 2>&1; then
  $SUDO apt-get update
  $SUDO apt-get install -y \
    python3 python3-venv python3-pip \
    libglib2.0-0 libgl1 libgomp1 libjpeg-dev zlib1g \
    ffmpeg v4l-utils unzip
fi
export TRAFFICRULES_EXTRA="${TRAFFICRULES_EXTRA:-runtime}"
bash scripts/install_linux.sh
echo "检查摄像头：v4l2-ctl --list-devices"
if ls /dev/rknpu* >/dev/null 2>&1; then
  echo "检测到 RKNPU 设备。"
else
  echo "未检测到 /dev/rknpu*，请确认 RKNN 驱动、内核和设备树。"
fi
source .venv/bin/activate
python - <<'PY'
try:
    from rknnlite.api import RKNNLite  # noqa: F401
    print("RKNNLite 可导入。")
except Exception as exc:
    print("RKNNLite 尚不可用：", exc)
    print("请按开发板系统版本安装匹配的 rknn-toolkit-lite2 / rknn runtime wheel。")
PY
echo "Armbian/RK3588 基础安装完成。自动采集：bash scripts/run_auto_camera.sh；开机自启：sudo bash scripts/install_systemd.sh"
"""
    install = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
EXTRA="${TRAFFICRULES_EXTRA:-vision}"
python -m pip install -e "app[$EXTRA]"
mkdir -p events logs models
echo "安装完成。自动采集：scripts/run_auto_camera.sh；复核页面：scripts/run_review.sh"
"""
    check_runtime = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
source .venv/bin/activate
python - <<'PY'
import importlib
import os
mods = ["cv2", "numpy"]
for name in mods:
    try:
        module = importlib.import_module(name)
        print(f"{name}: OK {getattr(module, '__version__', '')}")
    except Exception as exc:
        print(f"{name}: FAIL {exc}")
try:
    from rknnlite.api import RKNNLite  # noqa: F401
    print("rknnlite: OK")
except Exception as exc:
    print(f"rknnlite: FAIL {exc}")
print("rknpu devices:", [name for name in os.listdir('/dev') if name.startswith('rknpu')] if os.path.isdir('/dev') else [])
PY
"""
    run_auto_camera = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
source .venv/bin/activate
export PYTHONPATH="$BASE_DIR/app/src"

ARGS=()
if [[ -n "${TRAFFICRULES_CAMERA_SOURCE:-}" ]]; then
  ARGS+=(--source "$TRAFFICRULES_CAMERA_SOURCE")
fi
if [[ -n "${TRAFFICRULES_AUTO_DEVICE:-}" ]]; then
  ARGS+=(--device "$TRAFFICRULES_AUTO_DEVICE")
fi
if [[ -n "${TRAFFICRULES_AUTO_MAX_FRAMES:-}" ]]; then
  ARGS+=(--max-frames "$TRAFFICRULES_AUTO_MAX_FRAMES")
fi
if [[ -n "${TRAFFICRULES_EXPECTED_TRAFFIC_VECTOR:-}" ]]; then
  ARGS+=(--expected-traffic-vector "$TRAFFICRULES_EXPECTED_TRAFFIC_VECTOR")
fi

exec python -m trafficrules.cli \
  --config app/configs/deploy.json \
  --catalog app/data/violation_codes.json \
  auto-run camera "${ARGS[@]}"
"""
    run_review = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
source .venv/bin/activate
export PYTHONPATH="$BASE_DIR/app/src"
python -m trafficrules.cli --config app/configs/deploy.json --catalog app/data/violation_codes.json review --host 0.0.0.0 --port "${TRAFFICRULES_REVIEW_PORT:-8765}"
"""
    systemd_service = """[Unit]
Description=trafficrules front camera auto evidence recorder
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=__PACKAGE_DIR__
Environment=PYTHONUNBUFFERED=1
Environment=TRAFFICRULES_AUTO_DEVICE=cpu
ExecStart=__PACKAGE_DIR__/scripts/run_auto_camera.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    install_systemd = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_NAME="${TRAFFICRULES_SERVICE_NAME:-trafficrules-auto.service}"
SERVICE_PATH="/etc/systemd/system/$SERVICE_NAME"
if [[ "$(id -u)" -ne 0 ]]; then
  echo "请使用 sudo 运行：sudo bash scripts/install_systemd.sh"
  exit 1
fi
sed "s#__PACKAGE_DIR__#$BASE_DIR#g" "$BASE_DIR/scripts/trafficrules-auto.service" > "$SERVICE_PATH"
systemctl daemon-reload
systemctl enable "$SERVICE_NAME"
echo "已安装并启用 $SERVICE_NAME。启动：sudo systemctl start $SERVICE_NAME；查看日志：journalctl -u $SERVICE_NAME -f"
"""
    run_smoke = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
echo "请按实际模型填写参数，例如："
echo "python3 app/tools/rknn/smoke_test_rknn.py --model models/plate_ocr/model.rknn --image sample.jpg --width 144 --height 32 --channels 1 --layout nchw --normalize minus_0.5_div_0.5 --ctc-decode --charset models/plate_ocr/charset.txt"
"""
    _write_executable(package_root / "install_and_start.sh", one_click)
    _write_executable(scripts_root / "install_armbian_rk3588.sh", install_armbian)
    _write_executable(scripts_root / "install_linux.sh", install)
    _write_executable(scripts_root / "run_auto_camera.sh", run_auto_camera)
    _write_executable(scripts_root / "run_review.sh", run_review)
    _write_executable(scripts_root / "install_systemd.sh", install_systemd)
    (scripts_root / "trafficrules-auto.service").write_text(systemd_service, encoding="utf-8", newline="\n")
    _write_executable(scripts_root / "check_runtime.sh", check_runtime)
    _write_executable(scripts_root / "run_rknn_smoke.sh", run_smoke)


def _write_deploy_readme(package_root: Path, target: str) -> None:
    text = f"""# trafficrules 部署包

目标平台：{target}

## 一键安装

```bash
unzip {package_root.name}.zip
cd {package_root.name}
bash install_and_start.sh
```

这个脚本会自动安装依赖、创建 Python 环境、安装开机自启服务并启动自动采集。

如需手动分步排查，Armbian/RK3588 可运行：

```bash
bash scripts/install_armbian_rk3588.sh
```

## 启动复核 Web

```bash
bash scripts/run_review.sh
```

默认端口为 `8765`，可用 `TRAFFICRULES_REVIEW_PORT=8780` 修改。

## 启动自动采集

```bash
bash scripts/run_auto_camera.sh
```

该脚本会读取 `app/configs/deploy.json` 里的模型路径并启动摄像头自动分析。常用环境变量：

```bash
TRAFFICRULES_CAMERA_SOURCE=0
TRAFFICRULES_AUTO_DEVICE=cpu
TRAFFICRULES_EXPECTED_TRAFFIC_VECTOR=0,1
```

安装为开机自启：

```bash
sudo bash scripts/install_systemd.sh
sudo systemctl start trafficrules-auto.service
```

## 目录说明

```text
app/             程序源码、配置、违法代码库和文档
models/          本次选择打包的模型
scripts/         安装、自动采集、复核 Web 和 RKNN 烟测脚本
manifest.json    部署包清单
events/          运行后生成，本包不会预置真实事件
```

注意：本项目输出的是疑似候选证据包，不是执法结论。
"""
    (package_root / "README_DEPLOY.md").write_text(text, encoding="utf-8")


def _copy_tree(source: Path, target: Path) -> None:
    for path in source.rglob("*"):
        if not path.is_file() or _should_skip(path):
            continue
        _copy_file(path, target / path.relative_to(source))


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8", newline="\n")
    path.chmod(0o755)


def _should_skip(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts) or path.suffix in SKIP_SUFFIXES


def _resolve_inside(root: Path, path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not _is_relative_to(candidate, root):
        raise PermissionError(f"路径越界：{candidate}")
    return candidate


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def _safe_package_name(name: str) -> str:
    cleaned = _safe_path_part(name)
    return cleaned or "trafficrules_deploy"


def _safe_path_part(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in value.strip())
