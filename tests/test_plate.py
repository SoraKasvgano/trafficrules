from __future__ import annotations

import unittest
import tempfile
import json
from pathlib import Path

from trafficrules.dataset_tools import create_synthetic_ocr_dataset
from trafficrules.plate import RknnCtcPlateReader, _parse_hyperlpr_result, read_template_plate_from_file


class FakeRknnRuntime:
    def __init__(self, output):
        self.output = output
        self.released = False

    def inference(self, inputs):
        self.last_inputs = inputs
        return [self.output]

    def release(self):
        self.released = True


class PlateTest(unittest.TestCase):
    def test_parse_tuple_hyperlpr_result(self) -> None:
        text, confidence, bbox = _parse_hyperlpr_result(("粤B12345", 0.91, [1, 2, 3, 4]))
        self.assertEqual(text, "粤B12345")
        self.assertEqual(confidence, 0.91)
        self.assertEqual(bbox, (1.0, 2.0, 3.0, 4.0))

    def test_parse_hyperlpr3_list_result_with_plate_type(self) -> None:
        text, confidence, bbox = _parse_hyperlpr_result(["粤M1S00S", 0.54, 0, [550, 566, 700, 622]])
        self.assertEqual(text, "粤M1S00S")
        self.assertEqual(confidence, 0.54)
        self.assertEqual(bbox, (550.0, 566.0, 700.0, 622.0))

    def test_parse_dict_hyperlpr_result(self) -> None:
        text, confidence, bbox = _parse_hyperlpr_result({"code": "京A12345", "conf": 0.88, "box": [5, 6, 7, 8]})
        self.assertEqual(text, "京A12345")
        self.assertEqual(confidence, 0.88)
        self.assertEqual(bbox, (5.0, 6.0, 7.0, 8.0))

    def test_template_reader_reads_synthetic_ocr_plate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = create_synthetic_ocr_dataset(
                output_dir=Path(temp_dir) / "ocr",
                train_count=1,
                val_count=1,
            )
            relative_path, expected = result.val_manifest.read_text(encoding="utf-8").splitlines()[0].split()

            plate = read_template_plate_from_file(result.dataset_dir / relative_path)

            self.assertEqual(plate.text, expected)
            self.assertGreaterEqual(plate.confidence, 0.99)

    def test_rknn_ctc_reader_decodes_runtime_output(self) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise unittest.SkipTest("缺少 numpy，跳过 RKNN OCR 适配器测试") from exc

        with tempfile.TemporaryDirectory() as temp_dir:
            metadata = Path(temp_dir) / "ocr.json"
            metadata.write_text(
                json.dumps(
                    {
                        "charset": "AB",
                        "blank_index": 0,
                        "image_width": 8,
                        "image_height": 4,
                    }
                ),
                encoding="utf-8",
            )
            logits = np.array(
                [
                    [
                        [0.1, 5.0, 0.1],
                        [0.1, 5.0, 0.1],
                        [5.0, 0.1, 0.1],
                        [0.1, 0.1, 5.0],
                    ]
                ],
                dtype=np.float32,
            )
            runtime = FakeRknnRuntime(logits)
            reader = RknnCtcPlateReader("fake.rknn", metadata, runtime=runtime)
            image = np.zeros((12, 24, 3), dtype=np.uint8)

            plate = reader.read_plate(image)

            self.assertEqual(plate.text, "AB")
            self.assertGreater(plate.confidence, 0.9)
            self.assertEqual(runtime.last_inputs[0].shape, (1, 1, 4, 8))


if __name__ == "__main__":
    unittest.main()
