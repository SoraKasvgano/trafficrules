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

    copied_models = _copy_models(root_path, models_root, model_paths or {})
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
    _write_scripts(scripts_root, package_name=package_root.name)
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
            "install": "scripts/install_linux.sh",
            "review_ui": "scripts/run_review.sh",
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


def _write_scripts(scripts_root: Path, package_name: str) -> None:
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
echo "安装完成。运行：scripts/run_review.sh"
"""
    run_review = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
source .venv/bin/activate
export PYTHONPATH="$BASE_DIR/app/src"
python -m trafficrules.cli --config app/configs/deploy.json --catalog app/data/violation_codes.json review --host 0.0.0.0 --port "${TRAFFICRULES_REVIEW_PORT:-8765}"
"""
    run_smoke = """#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BASE_DIR"
echo "请按实际模型填写参数，例如："
echo "python3 app/tools/rknn/smoke_test_rknn.py --model models/plate_ocr/model.rknn --image sample.jpg --width 144 --height 32 --channels 1 --layout nchw --normalize minus_0.5_div_0.5 --ctc-decode --charset models/plate_ocr/charset.txt"
"""
    _write_executable(scripts_root / "install_linux.sh", install)
    _write_executable(scripts_root / "run_review.sh", run_review)
    _write_executable(scripts_root / "run_rknn_smoke.sh", run_smoke)


def _write_deploy_readme(package_root: Path, target: str) -> None:
    text = f"""# trafficrules 部署包

目标平台：{target}

## 一键安装

```bash
unzip {package_root.name}.zip
cd {package_root.name}
bash scripts/install_linux.sh
```

## 启动复核 Web

```bash
bash scripts/run_review.sh
```

默认端口为 `8765`，可用 `TRAFFICRULES_REVIEW_PORT=8780` 修改。

## 目录说明

```text
app/             程序源码、配置、违法代码库和文档
models/          本次选择打包的模型
scripts/         安装、启动和 RKNN 烟测脚本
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
