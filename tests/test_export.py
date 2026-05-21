from __future__ import annotations

import unittest
from unittest.mock import patch

from trafficrules.export import export_yolo_model


class FakeYOLO:
    def __init__(self, model_path: str) -> None:
        self.model_path = model_path

    def export(self, **kwargs):
        return "model.onnx"


class ExportTest(unittest.TestCase):
    def test_export_yolo_model(self) -> None:
        with patch("ultralytics.YOLO", FakeYOLO):
            result = export_yolo_model("model.pt", export_format="onnx", image_size=320)
        self.assertEqual(result.output.name, "model.onnx")


if __name__ == "__main__":
    unittest.main()

