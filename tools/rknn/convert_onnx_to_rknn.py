from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="将 ONNX 模型转换为 RK3588 可用的 RKNN 模型。")
    parser.add_argument("--onnx", required=True, help="输入 ONNX 模型路径。")
    parser.add_argument("--output", required=True, help="输出 RKNN 模型路径。")
    parser.add_argument("--target", default="rk3588", help="目标平台，例如 rk3588。")
    parser.add_argument("--dataset", help="INT8 量化校准集 txt，每行一个图片路径。")
    parser.add_argument("--quantize", action="store_true", help="启用 INT8 量化。")
    parser.add_argument(
        "--mean",
        nargs="+",
        type=float,
        default=[0, 0, 0],
        help="输入均值，检测模型通常 3 个值；灰度 OCR 可传 1 个值，例如 127.5。",
    )
    parser.add_argument(
        "--std",
        nargs="+",
        type=float,
        default=[255, 255, 255],
        help="输入标准差，检测模型通常 3 个值；灰度 OCR 可传 1 个值，例如 127.5。",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise RuntimeError("未安装 rknn-toolkit2，请在 Rockchip 支持的 x86 Linux 环境中运行。") from exc

    onnx_path = Path(args.onnx)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rknn = RKNN(verbose=True)
    try:
        rknn.config(
            target_platform=args.target,
            mean_values=[args.mean],
            std_values=[args.std],
        )
        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            raise RuntimeError(f"加载 ONNX 失败：{onnx_path}")

        ret = rknn.build(do_quantization=args.quantize, dataset=args.dataset)
        if ret != 0:
            raise RuntimeError("构建 RKNN 失败")

        ret = rknn.export_rknn(str(output_path))
        if ret != 0:
            raise RuntimeError(f"导出 RKNN 失败：{output_path}")
    finally:
        rknn.release()

    print(f"已导出 RKNN：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
