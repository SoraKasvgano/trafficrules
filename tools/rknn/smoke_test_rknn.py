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
        choices=["none", "0_1", "minus_0.5_div_0.5"],
        default="none",
        help="输入归一化方式；OCR CTC 模型通常用 minus_0.5_div_0.5。",
    )
    parser.add_argument("--channels", type=int, choices=[1, 3], default=3, help="输入通道数，OCR 灰度模型填 1。")
    parser.add_argument("--charset", help="可选 OCR 字符集文件，配合 --ctc-decode 解码第一路输出。")
    parser.add_argument("--ctc-decode", action="store_true", help="把第一路 [B,T,C] CTC 输出贪心解码为车牌。")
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

    if args.channels == 1:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
        tensor = image[:, :, None]
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_LINEAR)

    tensor = tensor.astype(np.float32 if args.normalize != "none" else np.uint8)
    if args.normalize == "0_1":
        tensor = tensor / 255.0
    elif args.normalize == "minus_0.5_div_0.5":
        tensor = (tensor / 255.0 - 0.5) / 0.5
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
    if args.ctc_decode:
        if not args.charset:
            raise RuntimeError("--ctc-decode 需要同时提供 --charset。")
        charset = "".join(char for char in Path(args.charset).read_text(encoding="utf-8") if not char.isspace())
        text, confidence = _ctc_greedy_decode(np.asarray(outputs[0]), charset)
        print(f"OCR 解码：{text or 'UNKNOWN'}，置信度：{confidence:.4f}")
    return 0


def _ctc_greedy_decode(logits, charset: str, blank_index: int = 0) -> tuple[str, float]:
    import numpy as np

    values = np.asarray(logits)
    if values.ndim == 3:
        values = values[0]
    shifted = values - values.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    ids = probs.argmax(axis=-1)
    best_probs = probs.max(axis=-1)
    chars: list[str] = []
    scores: list[float] = []
    previous = blank_index
    for token, probability in zip(ids.tolist(), best_probs.tolist()):
        if token != blank_index and token != previous:
            index = int(token) - 1
            if 0 <= index < len(charset):
                chars.append(charset[index])
                scores.append(float(probability))
        previous = int(token)
    return "".join(chars), sum(scores) / len(scores) if scores else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
