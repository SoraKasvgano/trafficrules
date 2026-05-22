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

    def test_update_classes_rewrites_dataset_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = TrainingWorkspace(root=temp_dir)
            workspace.create_empty_dataset("road_manual", ["license_plate"])

            result = workspace.update_classes(
                "road_manual",
                ["solid_line", "stop_line", "traffic_light_red", "solid_line"],
            )

            self.assertEqual(result["classes"], ["solid_line", "stop_line", "traffic_light_red"])
            self.assertEqual(workspace.read_classes("road_manual"), ["solid_line", "stop_line", "traffic_light_red"])
            yaml_text = Path(result["yaml"]).read_text(encoding="utf-8")
            self.assertIn("nc: 3", yaml_text)
            self.assertIn("0: solid_line", yaml_text)

    def test_update_classes_creates_yaml_for_imported_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = TrainingWorkspace(root=temp_dir)
            dataset_dir = workspace._dataset_dir("imported")
            (dataset_dir / "images" / "train").mkdir(parents=True)

            result = workspace.update_classes("imported", ["vehicle", "license_plate"])

            self.assertTrue(Path(result["yaml"]).is_file())
            self.assertEqual(workspace.read_classes("imported"), ["vehicle", "license_plate"])

    def test_dataset_path_guard(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = TrainingWorkspace(root=temp_dir)

            with self.assertRaises(PermissionError):
                workspace.image_path("plate_manual", "train", "../escape.jpg")

    def test_vlm_config_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = TrainingWorkspace(root=temp_dir)
            saved = workspace.save_vlm_config(
                {
                    "base_url": "http://localhost:9999/v1",
                    "model": "qwen3.5-vl-4b-instruct",
                    "api_key": "secret-key",
                    "api_key_env": "OPENAI_API_KEY",
                    "timeout_seconds": 42,
                    "min_confidence": 0.33,
                    "prompt": "请只输出 JSON",
                }
            )

            self.assertEqual(saved["base_url"], "http://localhost:9999/v1")
            self.assertEqual(saved["model"], "qwen3.5-vl-4b-instruct")
            self.assertEqual(saved["api_key"], "secret-key")
            self.assertEqual(saved["timeout_seconds"], 42)
            self.assertEqual(saved["min_confidence"], 0.33)
            self.assertEqual(saved["prompt"], "请只输出 JSON")
            self.assertTrue(Path(saved["path"]).is_file())
            self.assertEqual(workspace.get_vlm_config()["base_url"], "http://localhost:9999/v1")


if __name__ == "__main__":
    unittest.main()
