from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from trafficrules.training_ui import TrainingWorkspace


class TrainingWorkspaceTest(unittest.TestCase):
    def test_create_dataset_and_save_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = TrainingWorkspace(root=temp_dir)
            created = workspace.create_empty_dataset("plate_manual", ["license_plate"])

            self.assertIn("plate_manual.yaml", created["yaml"])
            self.assertEqual(workspace.read_classes("plate_manual"), ["license_plate"])

            image_dir = workspace._dataset_dir("plate_manual") / "images" / "train"
            image_dir.mkdir(parents=True, exist_ok=True)
            (image_dir / "frame.jpg").write_bytes(b"fake")

            result = workspace.save_labels(
                dataset="plate_manual",
                split="train",
                filename="frame.jpg",
                labels=[{"class_id": 0, "cx": 0.5, "cy": 0.6, "w": 0.2, "h": 0.1}],
            )

            self.assertEqual(result["labels"], 1)
            self.assertEqual(workspace.list_images("plate_manual", "train"), ["frame.jpg"])
            self.assertEqual(workspace.read_labels("plate_manual", "train", "frame.jpg")[0]["cx"], 0.5)

    def test_import_images_from_local_dir(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            source.mkdir()
            (source / "a.jpg").write_bytes(b"fake-a")
            (source / "b.png").write_bytes(b"fake-b")
            (source / "ignore.txt").write_text("ignore", encoding="utf-8")

            workspace = TrainingWorkspace(root=temp_dir)
            workspace.create_empty_dataset("plate_manual", ["license_plate"])
            result = workspace.import_images_from_dir(source, "plate_manual", "train")

            self.assertEqual(result["saved"], ["a.jpg", "b.png"])
            self.assertEqual(workspace.list_images("plate_manual", "train"), ["a.jpg", "b.png"])

    def test_dataset_path_guard(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = TrainingWorkspace(root=temp_dir)

            with self.assertRaises(PermissionError):
                workspace.image_path("plate_manual", "train", "../escape.jpg")


if __name__ == "__main__":
    unittest.main()
