from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from trafficrules.tusimple_tools import import_tusimple_lane_dataset


class TuSimpleToolsTest(unittest.TestCase):
    def test_import_tusimple_lane_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "tusimple"
            image_dir = source / "clips" / "0313-1" / "6040"
            image_dir.mkdir(parents=True)
            image_path = image_dir / "20.jpg"
            _write_tiny_jpeg(image_path)
            sample = {
                "raw_file": "clips/0313-1/6040/20.jpg",
                "h_samples": [160, 170, 180],
                "lanes": [[100, 110, 120], [-2, -2, -2]],
            }
            (source / "label_data_0313.json").write_text(json.dumps(sample) + "\n", encoding="utf-8")

            result = import_tusimple_lane_dataset(source, root / "out", val_ratio=0.0)

            self.assertEqual(result.train_images, 1)
            self.assertEqual(result.val_images, 0)
            self.assertEqual(result.lanes, 1)
            self.assertTrue(result.yaml_path.is_file())
            self.assertTrue((result.dataset_dir / "labels" / "train" / "clips_0313-1_6040_20.txt").is_file())
            rows = result.polyline_manifest.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(rows), 1)
            payload = json.loads(rows[0])
            self.assertEqual(payload["lanes"][0][0], {"x": 100.0, "y": 160.0})


def _write_tiny_jpeg(path: Path) -> None:
    try:
        from PIL import Image

        image = Image.new("RGB", (1280, 720), color=(20, 20, 20))
        image.save(path)
    except Exception:
        # 兜底写入最小 JPEG；导入器没有 Pillow 时会使用 TuSimple 默认尺寸。
        path.write_bytes(
            bytes.fromhex(
                "ffd8ffe000104a46494600010101006000600000ffdb00430003020203020203"
                "030303040304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc00011080001000103012200021101031101ffc4001400010000000000000000000000000000000000000008ffc4001410010000000000000000000000000000000000000000ffda000c03010002110311003f00b2c001ffd9"
            )
        )


if __name__ == "__main__":
    unittest.main()