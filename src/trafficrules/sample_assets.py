from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DemoAssetsResult:
    output_dir: Path
    files: list[Path]


def install_ultralytics_demo_assets(output_dir: str | Path = "samples") -> DemoAssetsResult:
    try:
        import ultralytics
    except ImportError as exc:
        raise RuntimeError("未安装 ultralytics，无法复制内置 demo 素材。") from exc

    source_dir = Path(ultralytics.__file__).resolve().parent / "assets"
    if not source_dir.is_dir():
        raise RuntimeError(f"未找到 ultralytics 素材目录：{source_dir}")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for name in ["bus.jpg", "zidane.jpg"]:
        source = source_dir / name
        if source.is_file():
            target = output / name
            shutil.copy2(source, target)
            copied.append(target)

    if not copied:
        raise RuntimeError(f"ultralytics 素材目录中没有可复制的 demo 图片：{source_dir}")
    return DemoAssetsResult(output_dir=output, files=copied)

