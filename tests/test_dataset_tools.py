from __future__ import annotations

import tempfile
import tarfile
import unittest
import zipfile
from pathlib import Path

from trafficrules.dataset_tools import (
    _bbox_to_yolo_label,
    create_synthetic_ocr_dataset,
    create_synthetic_plate_dataset,
    export_ocr_crops_from_yolo_dataset,
    extract_video_frames_to_dataset,
    import_ccpd_plate_dataset_from_zip,
    parse_ccpd_filename,
)


class DatasetToolsTest(unittest.TestCase):
    def test_bbox_to_yolo_label(self) -> None:
        label = _bbox_to_yolo_label((10, 20, 30, 60), width=100, height=100)
        self.assertEqual(label, "0 0.200000 0.400000 0.200000 0.400000\n")

    def test_parse_ccpd_filename(self) -> None:
        annotation = parse_ccpd_filename("025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-19_0_22_27_27_33_16-37-15.jpg")

        self.assertIsNotNone(annotation)
        assert annotation is not None
        self.assertEqual(annotation["bbox"], (154.0, 383.0, 386.0, 473.0))
        self.assertEqual(annotation["plate"], "粤AY339S")

    def test_extract_video_frames_to_dataset(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise unittest.SkipTest("缺少 opencv/numpy，跳过视频抽帧测试") from exc

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "sample.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                4,
                (64, 48),
            )
            try:
                for index in range(8):
                    frame = np.full((48, 64, 3), index * 20, dtype=np.uint8)
                    writer.write(frame)
            finally:
                writer.release()

            result = extract_video_frames_to_dataset(
                input_path=video_path,
                output_dir=root / "dataset",
                split="train",
                target_fps=2,
                max_frames=3,
            )

            self.assertEqual(result.frames, 3)
            self.assertEqual(len(list((root / "dataset" / "images" / "train").glob("*.jpg"))), 3)
            self.assertTrue((root / "dataset" / "dataset.yaml").is_file())

    def test_create_synthetic_ocr_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = create_synthetic_ocr_dataset(
                output_dir=Path(temp_dir) / "ocr",
                train_count=3,
                val_count=2,
            )

            self.assertEqual(result.train_images, 3)
            self.assertEqual(result.val_images, 2)
            self.assertTrue(result.train_manifest.is_file())
            self.assertTrue(result.charset_path.is_file())
            self.assertEqual(len(result.val_manifest.read_text(encoding="utf-8").splitlines()), 2)

    def test_export_ocr_crops_from_yolo_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            plate = create_synthetic_plate_dataset(
                output_dir=root / "plate_det",
                train_count=2,
                val_count=1,
            )

            result = export_ocr_crops_from_yolo_dataset(
                dataset_dir=plate.dataset_dir,
                output_dir=root / "ocr",
            )

            self.assertEqual(result.train_images, 2)
            self.assertEqual(result.val_images, 1)
            self.assertTrue((result.dataset_dir / "images" / "train").is_dir())
            self.assertTrue(result.charset_path.read_text(encoding="utf-8").strip())

    def test_import_ccpd_plate_dataset_from_zip(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise unittest.SkipTest("缺少 opencv/numpy，跳过 CCPD zip 导入测试") from exc

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive = root / "ccpd.zip"
            image = np.zeros((80, 120, 3), dtype=np.uint8)
            ccpd_name = "025-95_113-10&20_80&60-80&60_10&60_10&20_80&20-19_0_22_27_27_33_16-37-15.jpg"
            image_path = root / ccpd_name
            cv2.imwrite(str(image_path), image)
            with zipfile.ZipFile(archive, "w") as zip_file:
                zip_file.write(image_path, f"CCPD2020/ccpd_green/train/{ccpd_name}")

            result = import_ccpd_plate_dataset_from_zip(
                archive_path=archive,
                output_dir=root / "plate_ccpd",
                max_images=1,
                val_ratio=0.5,
            )

            self.assertEqual(result.val_images, 1)
            self.assertTrue(result.yaml_path.is_file())
            self.assertEqual(len(list((result.dataset_dir / "images" / "val").glob("*.jpg"))), 1)
            self.assertIn("粤AY339S", (result.dataset_dir / "ocr_val.txt").read_text(encoding="utf-8"))

    def test_import_ccpd_plate_dataset_from_tar(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise unittest.SkipTest("缺少 opencv/numpy，跳过 CCPD tar 导入测试") from exc

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive = root / "ccpd.tar"
            image = np.zeros((80, 120, 3), dtype=np.uint8)
            ccpd_name = "025-95_113-10&20_80&60-80&60_10&60_10&20_80&20-19_0_22_27_27_33_16-37-15.jpg"
            image_path = root / ccpd_name
            cv2.imwrite(str(image_path), image)
            with tarfile.open(archive, "w") as tar:
                tar.add(image_path, arcname=f"CCPD2019/ccpd_base/{ccpd_name}")

            result = import_ccpd_plate_dataset_from_zip(
                archive_path=archive,
                output_dir=root / "plate_ccpd",
                max_images=1,
                val_ratio=0.5,
                include_keywords=["ccpd_base"],
            )

            self.assertEqual(result.val_images, 1)
            self.assertTrue(result.yaml_path.is_file())
            self.assertIn("粤AY339S", (result.dataset_dir / "ocr_val.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
