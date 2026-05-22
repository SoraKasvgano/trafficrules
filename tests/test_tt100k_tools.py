from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from trafficrules.tt100k_tools import import_tt100k_dataset, summarize_tt100k_categories


class TT100KToolsTest(unittest.TestCase):
    def test_import_tt100k_dataset_from_zip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive = root / "tt100k.zip"
            annotation = {
                "types": ["p5", "ph5"],
                "imgs": {
                    "1": {
                        "path": "train/1.jpg",
                        "id": 1,
                        "objects": [
                            {"bbox": {"xmin": 10, "ymin": 20, "xmax": 50, "ymax": 60}, "category": "p5"}
                        ],
                    },
                    "2": {
                        "path": "test/2.jpg",
                        "id": 2,
                        "objects": [
                            {"bbox": {"xmin": 100, "ymin": 70, "xmax": 150, "ymax": 100}, "category": "ph5"}
                        ],
                    },
                },
            }
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("tt100k_2021/annotations_all.json", json.dumps(annotation))
                zf.writestr("tt100k_2021/train/1.jpg", _tiny_jpeg_bytes())
                zf.writestr("tt100k_2021/test/2.jpg", _tiny_jpeg_bytes())

            result = import_tt100k_dataset(
                archive,
                root / "out",
                max_images=None,
                val_ratio=0.0,
                min_objects_per_class=1,
            )

            self.assertEqual(result.train_images, 2)
            self.assertEqual(result.objects, 2)
            self.assertEqual(result.classes, 2)
            self.assertTrue(result.yaml_path.is_file())
            self.assertTrue(result.class_map_path.is_file())
            self.assertEqual(summarize_tt100k_categories(archive, top_k=1), [("p5", 1)])


def _tiny_jpeg_bytes() -> bytes:
    try:
        from PIL import Image
        import io

        buffer = io.BytesIO()
        Image.new("RGB", (200, 120), color=(40, 40, 40)).save(buffer, format="JPEG")
        return buffer.getvalue()
    except Exception:
        return bytes.fromhex(
            "ffd8ffe000104a46494600010101006000600000ffdb00430003020203020203"
            "030303040304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f171816141812141514ffdb00430103040405040509050509140d0b0d141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414ffc00011080001000103012200021101031101ffc4001400010000000000000000000000000000000000000008ffc4001410010000000000000000000000000000000000000000ffda000c03010002110311003f00b2c001ffd9"
        )


if __name__ == "__main__":
    unittest.main()
