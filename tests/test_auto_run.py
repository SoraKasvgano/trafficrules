from __future__ import annotations

import unittest

from trafficrules.auto_run import AutoRunOptions, build_auto_analyzer, validate_auto_run_options
from trafficrules.cli import _model_path_from_args_or_config, _plate_reader_from_args_or_config
from trafficrules.config import AppConfig


class AutoRunTest(unittest.TestCase):
    def test_build_auto_analyzer_requires_ocr_model_for_ctc(self) -> None:
        with self.assertRaises(ValueError):
            validate_auto_run_options(
                AutoRunOptions(
                    source="demo.mp4",
                    vehicle_model="yolo11n.pt",
                    plate_reader="ctc-onnx",
                )
            )

    def test_model_path_can_be_read_from_config(self) -> None:
        config = AppConfig(models={"vehicle_detector": {"path": "models/vehicle.onnx"}})

        self.assertEqual(
            _model_path_from_args_or_config(None, config, "vehicle_detector"),
            "models/vehicle.onnx",
        )
        self.assertEqual(
            _model_path_from_args_or_config("override.pt", config, "vehicle_detector"),
            "override.pt",
        )

    def test_plate_reader_auto_selects_onnx_ctc_from_config(self) -> None:
        config = AppConfig(models={"plate_ocr": {"path": "models/plate_ocr.onnx"}})

        self.assertEqual(_plate_reader_from_args_or_config("unknown", config), "ctc-onnx")
        self.assertEqual(_plate_reader_from_args_or_config("none", config), "none")

    def test_plate_reader_auto_selects_rknn_ctc_from_config(self) -> None:
        config = AppConfig(models={"plate_ocr": {"path": "models/plate_ocr.rknn"}})

        self.assertEqual(_plate_reader_from_args_or_config("unknown", config), "ctc-rknn")

    def test_build_auto_analyzer_accepts_rknn_detection_models(self) -> None:
        analyzer = build_auto_analyzer(
            AutoRunOptions(
                source="demo.mp4",
                vehicle_model="models/vehicle.rknn",
                plate_reader="none",
                model_configs={
                    "vehicle_detector": {
                        "input_size": [640, 640],
                        "names": ["vehicle"],
                    }
                },
            )
        )

        self.assertEqual(analyzer.__class__.__name__, "PlateAssociationAnalyzer")


if __name__ == "__main__":
    unittest.main()
