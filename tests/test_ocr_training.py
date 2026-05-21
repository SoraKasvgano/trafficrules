from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from trafficrules.dataset_tools import create_synthetic_ocr_dataset
from trafficrules.ocr_training import (
    ctc_greedy_decode,
    export_ocr_to_onnx,
    load_ocr_charset,
    read_ocr_manifest,
    train_ocr_ctc,
)


class OcrTrainingTest(unittest.TestCase):
    def test_load_charset_deduplicates_and_ignores_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "charset.txt"
            path.write_text("A B\nA粤B\n", encoding="utf-8")

            self.assertEqual(load_ocr_charset(path), "AB粤")

    def test_read_manifest_uses_dataset_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "train.txt"
            manifest.write_text("images/train/a.jpg 粤B12345\n", encoding="utf-8")

            samples = read_ocr_manifest(manifest, dataset_dir=root)

            self.assertEqual(samples[0].image_path, root / "images" / "train" / "a.jpg")
            self.assertEqual(samples[0].text, "粤B12345")

    def test_ctc_decode_collapses_repeats_and_blank(self) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise unittest.SkipTest("缺少 numpy，跳过 CTC 解码测试") from exc

        logits = np.array(
            [
                [4.0, 0.1, 0.1, 0.1],
                [0.1, 4.0, 0.1, 0.1],
                [0.1, 4.0, 0.1, 0.1],
                [4.0, 0.1, 0.1, 0.1],
                [0.1, 0.1, 4.0, 0.1],
                [0.1, 0.1, 0.1, 4.0],
            ],
            dtype=np.float32,
        )

        text, confidence = ctc_greedy_decode(logits, "ABC")

        self.assertEqual(text, "ABC")
        self.assertGreater(confidence, 0.9)

    def test_train_and_export_tiny_ocr_smoke(self) -> None:
        try:
            import onnx  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest("缺少 torch/onnx，跳过 OCR 训练导出烟测") from exc

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = create_synthetic_ocr_dataset(
                output_dir=root / "ocr",
                train_count=4,
                val_count=2,
                plate_length=3,
                width=96,
                height=32,
                charset="ABC123",
            )

            result = train_ocr_ctc(
                dataset_dir=dataset.dataset_dir,
                epochs=1,
                batch=2,
                image_width=96,
                image_height=32,
                project=root / "runs" / "ocr",
                name="smoke",
            )
            exported = export_ocr_to_onnx(result.best_model)

            self.assertTrue(result.best_model.is_file())
            self.assertTrue(result.metrics_path.is_file())
            self.assertTrue(exported.output.is_file())
            self.assertTrue(exported.metadata_path.is_file())


if __name__ == "__main__":
    unittest.main()
