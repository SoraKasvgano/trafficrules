from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from trafficrules.culane_tools import import_culane_dataset


class CULaneToolsTest(unittest.TestCase):
    def test_import_culane_dataset_from_train_list(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "culane"
            image_dir = source / "driver_23_30frame" / "05151649_0422.MP4"
            image_dir.mkdir(parents=True)
            image_path = image_dir / "00000.jpg"
            _write_tiny_jpeg(image_path)
            image_path.with_suffix(".lines.txt").write_text(
                "100 500 200 420 300 350\n400 500 430 420 450 350\n",
                encoding="utf-8",
            )
            list_dir = source / "list"
            list_dir.mkdir()
            list_dir.joinpath("train_gt.txt").write_text(
                "/driver_23_30frame/05151649_0422.MP4/00000.jpg 1 1 0 0\n",
                encoding="utf-8",
            )

            result = import_culane_dataset(source, root / "out")

            self.assertEqual(result.train_images, 1)
            self.assertEqual(result.val_images, 0)
            self.assertEqual(result.lanes, 2)
            self.assertTrue(result.yaml_path.is_file())
            self.assertTrue((result.dataset_dir / "labels" / "train" / "driver_23_30frame_05151649_0422.MP4_00000.txt").is_file())
            rows = result.polyline_manifest.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(rows), 1)
            payload = json.loads(rows[0])
            self.assertEqual(payload["lanes"][0][0], {"x": 100.0, "y": 500.0})


def _write_tiny_jpeg(path: Path) -> None:
    try:
        from PIL import Image

        image = Image.new("RGB", (1640, 590), color=(30, 30, 30))
        image.save(path)
    except Exception:
        path.write_bytes(
            bytes.fromhex(
                "ffd8ffe000104a46494600010101006000600000ffdb00430003020203020203"
                "030303040304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc00011080001000103012200021101031101ffc4001400010000000000000000000000000000000000000008ffc4001410010000000000000000000000000000000000000000ffda000c03010002110311003f00b2c001ffd9"
            )
        )


if __name__ == "__main__":
    unittest.main()