from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class OcrSample:
    image_path: Path
    text: str


@dataclass(frozen=True, slots=True)
class OcrTrainResult:
    run_dir: Path
    best_model: Path
    last_model: Path
    metrics_path: Path
    charset_path: Path


@dataclass(frozen=True, slots=True)
class OcrExportResult:
    output: Path
    metadata_path: Path


@dataclass(frozen=True, slots=True)
class OcrPrediction:
    text: str
    confidence: float


def load_ocr_charset(path: str | Path) -> str:
    """读取 OCR 字符集，自动去重并保留原始顺序。"""

    content = Path(path).read_text(encoding="utf-8")
    chars: list[str] = []
    seen: set[str] = set()
    for char in content:
        if char.isspace() or char in seen:
            continue
        chars.append(char)
        seen.add(char)
    if not chars:
        raise ValueError(f"OCR 字符集为空：{path}")
    return "".join(chars)


def read_ocr_manifest(path: str | Path, dataset_dir: str | Path | None = None) -> list[OcrSample]:
    """读取 OCR 清单，格式为：图片相对路径 车牌文字。"""

    manifest = Path(path)
    base = Path(dataset_dir) if dataset_dir is not None else manifest.parent
    samples: list[OcrSample] = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"OCR 清单第 {line_number} 行格式错误：{manifest}")
        image_part, text = parts
        image_path = Path(image_part)
        if not image_path.is_absolute():
            image_path = base / image_path
        samples.append(OcrSample(image_path=image_path, text=text.strip()))
    return samples


def derive_charset_from_manifests(paths: Iterable[str | Path], dataset_dir: str | Path | None = None) -> str:
    chars: set[str] = set()
    for path in paths:
        manifest = Path(path)
        if not manifest.exists():
            continue
        for sample in read_ocr_manifest(manifest, dataset_dir=dataset_dir):
            chars.update(sample.text)
    if not chars:
        raise ValueError("无法从 OCR 清单中推导字符集，请提供 charset.txt。")
    return "".join(sorted(chars))


def train_ocr_ctc(
    dataset_dir: str | Path,
    train_manifest: str | Path | None = None,
    val_manifest: str | Path | None = None,
    charset_path: str | Path | None = None,
    epochs: int = 10,
    batch: int = 16,
    learning_rate: float = 1e-3,
    image_width: int = 160,
    image_height: int = 48,
    device: str = "cpu",
    project: str | Path = "runs/ocr",
    name: str = "plate_ocr_ctc",
    workers: int = 0,
) -> OcrTrainResult:
    """训练一个轻量卷积 CTC 车牌 OCR 模型。

    这个模型刻意避开循环层，便于后续按静态输入尺寸导出 ONNX，再转 RKNN。
    """

    torch, nn, data = _require_torch()
    cv2, np = _require_cv2_numpy()
    device = _normalize_torch_device(device, torch)

    if epochs <= 0:
        raise ValueError("epochs 必须大于 0")
    if batch <= 0:
        raise ValueError("batch 必须大于 0")

    dataset_root = Path(dataset_dir)
    train_path = Path(train_manifest) if train_manifest else dataset_root / "train.txt"
    val_path = Path(val_manifest) if val_manifest else dataset_root / "val.txt"
    if charset_path:
        charset = load_ocr_charset(charset_path)
    else:
        charset = derive_charset_from_manifests([train_path, val_path], dataset_dir=dataset_root)

    char_to_id = {char: index + 1 for index, char in enumerate(charset)}
    train_samples = read_ocr_manifest(train_path, dataset_dir=dataset_root)
    val_samples = read_ocr_manifest(val_path, dataset_dir=dataset_root)
    _validate_samples(train_samples + val_samples, char_to_id)

    run_dir = Path(project) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    saved_charset = run_dir / "charset.txt"
    saved_charset.write_text(charset + "\n", encoding="utf-8")

    model = _build_tiny_ctc_model(num_classes=len(charset) + 1)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    train_dataset = _OcrTorchDataset(train_samples, char_to_id, image_width, image_height, augment=True, cv2=cv2, np=np)
    val_dataset = _OcrTorchDataset(val_samples, char_to_id, image_width, image_height, augment=False, cv2=cv2, np=np)
    train_loader = data.DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        collate_fn=_ocr_collate,
    )
    val_loader = data.DataLoader(
        val_dataset,
        batch_size=batch,
        shuffle=False,
        num_workers=workers,
        collate_fn=_ocr_collate,
    )

    metrics: list[dict[str, float | int]] = []
    best_score = (-1.0, math.inf)
    best_model = run_dir / "best.pt"
    last_model = run_dir / "last.pt"
    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, optimizer, criterion, device, torch)
        val_loss, val_accuracy = _evaluate_ocr_model(model, val_loader, criterion, device, charset, torch)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_exact_accuracy": val_accuracy,
        }
        metrics.append(row)
        _save_ocr_checkpoint(last_model, model, charset, image_width, image_height, row, torch)
        score = (val_accuracy, -val_loss)
        if score > best_score:
            best_score = score
            _save_ocr_checkpoint(best_model, model, charset, image_width, image_height, row, torch)

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return OcrTrainResult(
        run_dir=run_dir,
        best_model=best_model,
        last_model=last_model,
        metrics_path=metrics_path,
        charset_path=saved_charset,
    )


def export_ocr_to_onnx(
    model_path: str | Path,
    output_path: str | Path | None = None,
    device: str = "cpu",
    opset: int = 12,
) -> OcrExportResult:
    """导出轻量 OCR 模型为静态 ONNX，适合继续用 RKNN-Toolkit2 转换。"""

    torch, _, _ = _require_torch()
    _require_onnx_export_dependencies()
    device = _normalize_torch_device(device, torch)
    checkpoint = _load_ocr_checkpoint(model_path, device=device, torch=torch)
    charset = str(checkpoint["charset"])
    image_width = int(checkpoint["image_width"])
    image_height = int(checkpoint["image_height"])
    model = _build_tiny_ctc_model(num_classes=len(charset) + 1)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    output = Path(output_path) if output_path else Path(model_path).with_suffix(".onnx")
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 1, image_height, image_width, dtype=torch.float32, device=device)
    export_kwargs = {
        "input_names": ["images"],
        "output_names": ["logits"],
        "opset_version": opset,
        "dynamic_axes": None,
    }
    try:
        torch.onnx.export(model, dummy, str(output), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(output), **export_kwargs)
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "model": "tiny_ctc_ocr",
                "charset": charset,
                "blank_index": 0,
                "image_width": image_width,
                "image_height": image_height,
                "input_name": "images",
                "output_name": "logits",
                "output_layout": "batch_time_class",
                "normalization": "grayscale_resize_float_minus_0.5_div_0.5",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return OcrExportResult(output=output, metadata_path=metadata_path)


def predict_with_torch_ocr(model_path: str | Path, image: Any, device: str = "cpu") -> OcrPrediction:
    torch, _, _ = _require_torch()
    device = _normalize_torch_device(device, torch)
    checkpoint = _load_ocr_checkpoint(model_path, device=device, torch=torch)
    charset = str(checkpoint["charset"])
    image_width = int(checkpoint["image_width"])
    image_height = int(checkpoint["image_height"])
    model = _build_tiny_ctc_model(num_classes=len(charset) + 1)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    array = preprocess_ocr_image(image, image_width=image_width, image_height=image_height)
    tensor = torch.from_numpy(array).to(device)
    with torch.no_grad():
        logits = model(tensor)
    text, confidence = ctc_greedy_decode(logits.detach().cpu().numpy(), charset)
    return OcrPrediction(text=text or "UNKNOWN", confidence=confidence)


def predict_with_onnx_ocr(model_path: str | Path, image: Any, metadata_path: str | Path | None = None) -> OcrPrediction:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("未安装 onnxruntime，无法运行 ONNX OCR 推理。") from exc

    metadata = load_ocr_onnx_metadata(metadata_path or Path(model_path).with_suffix(".json"))
    array = preprocess_ocr_image(
        image,
        image_width=int(metadata["image_width"]),
        image_height=int(metadata["image_height"]),
    )
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = str(metadata.get("input_name") or session.get_inputs()[0].name)
    output = session.run(None, {input_name: array})[0]
    text, confidence = ctc_greedy_decode(output, str(metadata["charset"]))
    return OcrPrediction(text=text or "UNKNOWN", confidence=confidence)


def load_ocr_onnx_metadata(path: str | Path) -> dict[str, Any]:
    metadata_path = Path(path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"缺少 OCR ONNX 元数据文件：{metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def preprocess_ocr_image(image: Any, image_width: int = 160, image_height: int = 48):
    """把车牌裁剪图转成模型输入：NCHW、灰度、float32、范围约 [-1, 1]。"""

    cv2, np = _require_cv2_numpy()
    if isinstance(image, (str, Path)):
        raw = cv2.imread(str(image))
        if raw is None:
            raise RuntimeError(f"无法读取图片：{image}")
    else:
        raw = image
    if raw is None:
        raise RuntimeError("OCR 输入图片为空。")
    if len(raw.shape) == 2:
        gray = raw
    else:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - 0.5) / 0.5
    return normalized[None, None, :, :]


def ctc_greedy_decode(logits: Any, charset: str, blank_index: int = 0) -> tuple[str, float]:
    """对 CTC 输出做贪心解码，返回文字和粗略置信度。"""

    _, np = _require_numpy()
    values = logits.detach().cpu().numpy() if hasattr(logits, "detach") else np.asarray(logits)
    if values.ndim == 3:
        values = values[0]
    if values.ndim != 2:
        raise ValueError(f"CTC logits 维度应为 [T,C] 或 [B,T,C]，实际：{values.shape}")
    probs = _softmax(values, axis=-1)
    ids = probs.argmax(axis=-1)
    best_probs = probs.max(axis=-1)

    chars: list[str] = []
    char_scores: list[float] = []
    previous = blank_index
    for token, probability in zip(ids.tolist(), best_probs.tolist()):
        if token != blank_index and token != previous:
            char_index = int(token) - 1
            if 0 <= char_index < len(charset):
                chars.append(charset[char_index])
                char_scores.append(float(probability))
        previous = int(token)
    confidence = sum(char_scores) / len(char_scores) if char_scores else 0.0
    return "".join(chars), float(confidence)


def _train_one_epoch(model, loader, optimizer, criterion, device: str, torch) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    for images, targets, target_lengths, texts in loader:
        del texts
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        log_probs = logits.log_softmax(dim=2).permute(1, 0, 2)
        input_lengths = torch.full(
            size=(images.shape[0],),
            fill_value=logits.shape[1],
            dtype=torch.long,
            device=device,
        )
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        loss.backward()
        optimizer.step()
        batch_size = images.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size
    return total_loss / max(1, total_items)


def _evaluate_ocr_model(model, loader, criterion, device: str, charset: str, torch) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    correct = 0
    with torch.no_grad():
        for images, targets, target_lengths, texts in loader:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)
            logits = model(images)
            log_probs = logits.log_softmax(dim=2).permute(1, 0, 2)
            input_lengths = torch.full(
                size=(images.shape[0],),
                fill_value=logits.shape[1],
                dtype=torch.long,
                device=device,
            )
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            predictions = _decode_batch(logits.detach().cpu().numpy(), charset)
            correct += sum(1 for prediction, expected in zip(predictions, texts) if prediction == expected)
            batch_size = images.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_items += batch_size
    return total_loss / max(1, total_items), correct / max(1, total_items)


def _decode_batch(logits, charset: str) -> list[str]:
    return [ctc_greedy_decode(logit, charset)[0] for logit in logits]


class _OcrTorchDataset:
    def __init__(
        self,
        samples: list[OcrSample],
        char_to_id: dict[str, int],
        image_width: int,
        image_height: int,
        augment: bool,
        cv2,
        np,
    ) -> None:
        self.samples = samples
        self.char_to_id = char_to_id
        self.image_width = image_width
        self.image_height = image_height
        self.augment = augment
        self.cv2 = cv2
        self.np = np

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = self.cv2.imread(str(sample.image_path))
        if image is None:
            raise RuntimeError(f"无法读取 OCR 图片：{sample.image_path}")
        if self.augment:
            image = _augment_ocr_image(image, self.cv2, self.np)
        array = preprocess_ocr_image(image, self.image_width, self.image_height)[0]
        target = [self.char_to_id[char] for char in sample.text]
        return array, target, sample.text


def _ocr_collate(batch):
    torch, _, _ = _require_torch()
    _, np = _require_numpy()
    images = torch.from_numpy(np.stack([item[0] for item in batch]).astype(np.float32))
    targets = torch.tensor([token for item in batch for token in item[1]], dtype=torch.long)
    target_lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
    texts = [item[2] for item in batch]
    return images, targets, target_lengths, texts


def _augment_ocr_image(image, cv2, np):
    augmented = image.copy()
    if np.random.rand() < 0.35:
        alpha = 0.85 + np.random.rand() * 0.3
        beta = int(np.random.randint(-12, 13))
        augmented = cv2.convertScaleAbs(augmented, alpha=alpha, beta=beta)
    if np.random.rand() < 0.20:
        augmented = cv2.GaussianBlur(augmented, (3, 3), 0)
    if np.random.rand() < 0.25:
        noise = np.random.normal(0, 4, augmented.shape).astype(np.int16)
        augmented = np.clip(augmented.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return augmented


def _validate_samples(samples: list[OcrSample], char_to_id: dict[str, int]) -> None:
    if not samples:
        raise ValueError("OCR 样本为空。")
    unknown: set[str] = set()
    missing: list[Path] = []
    for sample in samples:
        if not sample.image_path.exists():
            missing.append(sample.image_path)
        for char in sample.text:
            if char not in char_to_id:
                unknown.add(char)
    if missing:
        raise FileNotFoundError(f"OCR 图片不存在，例如：{missing[0]}")
    if unknown:
        raise ValueError(f"OCR 字符集缺少字符：{''.join(sorted(unknown))}")


def _save_ocr_checkpoint(path: Path, model, charset: str, image_width: int, image_height: int, metrics: dict[str, Any], torch) -> None:
    torch.save(
        {
            "model": "tiny_ctc_ocr",
            "state_dict": model.state_dict(),
            "charset": charset,
            "blank_index": 0,
            "image_width": image_width,
            "image_height": image_height,
            "metrics": metrics,
        },
        path,
    )


def _load_ocr_checkpoint(path: str | Path, device: str, torch) -> dict[str, Any]:
    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location=device)
    required = {"state_dict", "charset", "image_width", "image_height"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"OCR checkpoint 缺少字段：{', '.join(sorted(missing))}")
    return checkpoint


def _build_tiny_ctc_model(num_classes: int):
    _, nn, _ = _require_torch()

    class TinyCtcOcrNet(nn.Module):
        def __init__(self, classes: int) -> None:
            super().__init__()
            self.features = nn.Sequential(
                _conv_block(nn, 1, 32),
                nn.MaxPool2d(2, 2),
                _conv_block(nn, 32, 64),
                nn.MaxPool2d(2, 2),
                _conv_block(nn, 64, 128),
                _conv_block(nn, 128, 128),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                _conv_block(nn, 128, 192),
                _conv_block(nn, 192, 192),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
                _conv_block(nn, 192, 256),
            )
            self.classifier = nn.Conv1d(256, classes, kernel_size=1)

        def forward(self, images):
            x = self.features(images)
            x = x.mean(dim=2)
            x = self.classifier(x)
            return x.permute(0, 2, 1).contiguous()

    return TinyCtcOcrNet(num_classes)


def _conv_block(nn, in_channels: int, out_channels: int):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _softmax(values, axis: int = -1):
    _, np = _require_numpy()
    shifted = values - values.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def _require_torch():
    try:
        import torch
        from torch import nn
        from torch.utils import data
    except ImportError as exc:
        raise RuntimeError("OCR 训练/导出需要安装 PyTorch，例如 pip install -e .[ocr]。") from exc
    return torch, nn, data


def _require_cv2_numpy():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OCR 数据读取需要 opencv-python 和 numpy。") from exc
    return cv2, np


def _require_onnx_export_dependencies() -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("导出 ONNX 需要安装 onnx，例如 pip install -e .[ocr]。") from exc


def _normalize_torch_device(device: str | int | None, torch) -> str:
    value = str(device or "cpu").strip().lower()
    if value.isdigit():
        if not torch.cuda.is_available():
            raise RuntimeError("当前 PyTorch 环境没有可用 CUDA，OCR 训练设备请填写 cpu。")
        return f"cuda:{value}"
    if value == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("当前 PyTorch 环境没有可用 CUDA，OCR 训练设备请填写 cpu。")
        return "cuda:0"
    return value


def _require_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OCR 解码需要 numpy。") from exc
    return None, np
