from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from trafficrules.deployment_package import create_deployment_package


class DeploymentPackageTest(unittest.TestCase):
    def test_create_deployment_package_includes_app_config_and_models(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "src" / "trafficrules").mkdir(parents=True)
            (root / "src" / "trafficrules" / "__init__.py").write_text("", encoding="utf-8")
            (root / "configs").mkdir()
            (root / "configs" / "default.json").write_text(
                json.dumps(
                    {
                        "models": {
                            "plate_detector": {
                                "name": "old",
                                "path": "models/plate.onnx",
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (root / "data").mkdir()
            (root / "data" / "violation_codes.json").write_text("[]", encoding="utf-8")
            (root / "README.md").write_text("# demo", encoding="utf-8")
            (root / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
            (root / "models").mkdir()
            (root / "models" / "plate.onnx").write_bytes(b"fake-model")
            (root / "models" / "ocr.json").write_text("{}", encoding="utf-8")

            result = create_deployment_package(
                root=root,
                output="runs/deploy/pkg.zip",
                target="rk3588",
                package_name="pkg",
                model_paths={
                    "plate_ocr_metadata": "models/ocr.json",
                },
            )

            self.assertEqual(result.model_count, 2)
            self.assertTrue(result.output.is_file())
            with zipfile.ZipFile(result.output) as archive:
                names = set(archive.namelist())
                self.assertIn("pkg/manifest.json", names)
                self.assertIn("pkg/install_and_start.sh", names)
                self.assertIn("pkg/app/configs/deploy.json", names)
                self.assertIn("pkg/models/plate_detector/plate.onnx", names)
                self.assertIn("pkg/scripts/install_armbian_rk3588.sh", names)
                self.assertIn("pkg/scripts/install_linux.sh", names)
                self.assertIn("pkg/scripts/check_runtime.sh", names)
                self.assertIn("pkg/scripts/run_auto_camera.sh", names)
                self.assertIn("pkg/scripts/install_systemd.sh", names)
                self.assertIn("pkg/scripts/trafficrules-auto.service", names)
                deploy_config = json.loads(archive.read("pkg/app/configs/deploy.json").decode("utf-8"))
                self.assertEqual(deploy_config["models"]["plate_detector"]["path"], "models/plate_detector/plate.onnx")
                manifest = json.loads(archive.read("pkg/manifest.json").decode("utf-8"))
                self.assertEqual(manifest["entrypoints"]["one_click"], "install_and_start.sh")
                self.assertEqual(manifest["entrypoints"]["auto_camera"], "scripts/run_auto_camera.sh")
                self.assertEqual(
                    manifest["entrypoints"]["install_armbian_rk3588"],
                    "scripts/install_armbian_rk3588.sh",
                )

    def test_package_rejects_paths_outside_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            outside = root.parent / "outside-model.onnx"
            outside.write_bytes(b"fake")
            try:
                with self.assertRaises(PermissionError):
                    create_deployment_package(
                        root=root,
                        output="pkg.zip",
                        model_paths={"plate_detector": outside},
                    )
            finally:
                outside.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
