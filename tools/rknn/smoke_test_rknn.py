from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="在 RK3588 板端烟测 RKNN 模型加载和单次推理。")
    parser.add_argument("--model", required=True, help="输入 RKNN 模型路径。")
    parser.add_argument("--image", required=True, help="输入测试图片路径。")
    parser.add_argument("--width", type=int, required=True, help="模型输入宽度。")
    parser.add_argument("--height", type=int, required=True, help="模型输入高度。")
    parser.add_argument(
        "--layout",
        choices=["nhwc", "nchw"],
        default="nhwc",
        help="输入张量布局，默认 nhwc。",
    )
    parser.add_argument(
        "--normalize",
        choices=["none", "0_1"],
        default="none",
        help="是否把图片从 0-255 归一化到 0-1。",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        import cv2
        import numpy as np
        from rknnlite.api import RKNNLite
    except ImportError as exc:
        raise RuntimeError("缺少 cv2、numpy 或 rknn-toolkit-lite2，请在 RK3588 板端环境安装后再运行。") from exc

    model_path = Path(args.model)
    image_path = Path(args.image)
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"无法读取测试图片：{image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
    tensor = image.astype(np.float32 if args.normalize == "0_1" else np.uint8)
    if args.normalize == "0_1":
        tensor = tensor / 255.0
    if args.layout == "nchw":
        tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)

    rknn = RKNNLite()
    try:
        ret = rknn.load_rknn(str(model_path))
        if ret != 0:
            raise RuntimeError(f"加载 RKNN 失败：{model_path}")
        ret = rknn.init_runtime()
        if ret != 0:
            raise RuntimeError("初始化 RKNN runtime 失败")
        outputs = rknn.inference(inputs=[tensor])
    finally:
        rknn.release()

    print(f"模型：{model_path}")
    print(f"图片：{image_path}")
    print(f"输入：shape={tensor.shape}, dtype={tensor.dtype}, layout={args.layout}")
    if outputs is None:
        print("输出：None")
        return 1
    for index, output in enumerate(outputs):
        array = np.asarray(output)
        print(f"输出 {index}: shape={array.shape}, dtype={array.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
